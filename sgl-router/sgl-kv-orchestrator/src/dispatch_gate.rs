// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Router-Side Denning Working-Set Cohort Admission & Cache-Resident Priority Dispatch Gate.
//!
//! Breaks multi-turn L1+L2 FCFS thrashing convoys by keeping each worker's active cohort
//! inside live GPU L1 (`gpu_kv_total_tokens`) + bounded L2 headroom while holding excess
//! arrivals in an async Router Priority Queue:
//! - Active cohort members (returning turns in-flight or finished `< cohort_idle_timeout_ms`,
//!   or RL siblings sharing an L1-hot prompt group) get Tier 0 (`L1Hot`) / Tier 1 (`L2Warm`)
//!   priority and bypass cold-cohort gating so they hit GPU L1 at ~0ms load and finish rapidly.
//! - Non-cohort / cold sessions enter a worker's cohort only when:
//!   (1) `cohort_tokens_on_W + req_tokens <= cohort_token_budget_on_W` (auto-sized from live
//!   `gpu_kv_total_tokens` and L2 utilization) & GPU KV/offload headroom allows, OR
//!   (2) work-conserving floor (`active_reqs < 2`) so GPUs never sit idle, OR
//!   (3) one-at-a-time anti-starvation for the SINGLE oldest waiting non-cohort request past
//!   `dispatch_aging_deadline_ms` (preventing simultaneous cold-flood collapse).
//! - Fires immediate non-blocking lookahead `PREFETCH_SEGMENT` (`p = 1.0`) for top-2
//!   head-of-line non-L1Hot waiters BEFORE their worker slot opens.
//! - Works seamlessly with zero client hints/events (via leading-token prefix-hash session
//!   fingerprinting and Router Radix-tree L1 match) while exploiting optional `kv_context`.

use crate::{config::TokenOrchestratorConfig, telemetry::ClusterTelemetry};
use serde::Serialize;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex, RwLock},
    time::{Duration, Instant},
};
use tokio::sync::oneshot;

const MAX_TRACKED_SESSIONS: usize = 4096;
const MAX_TRACKED_GROUPS: usize = 1024;
/// Maximum time an L1-hot Tier-0 request waits for its exact L1-hot worker before spilling
/// to an eligible sibling worker.
const L1_AFFINITY_HOLD_MS: f64 = 2_000.0;
/// Minimum spacing between one-at-a-time soft-aged cold admissions on the same worker so
/// multiple cold waiters crossing `dispatch_aging_deadline_ms` never flood L1 at once.
const AGED_COLD_PACING_MS: u64 = 15_000;
/// Minimum spacing between one-at-a-time hard-aged Tail SLA rescues on the same worker
/// once a waiter crosses `dispatch_hard_aging_deadline_ms` (`85s`).
const HARD_AGED_PACING_MS: u64 = 8_000;

/// Locality tier used by the Router Priority Queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalityTier {
    /// Session or RL prompt group is currently resident in a worker's GPU L1 KV cache.
    L1Hot = 0,
    /// Active cohort member or shared prefix warm in shared Mooncake L2 DRAM.
    L2Warm = 1,
    /// Non-cohort Turn-0 request or long-idle session evicted past L2 DRAM.
    L3Cold = 2,
}

/// Request metadata passed into `DispatchGate::acquire`.
#[derive(Clone, Debug)]
pub struct DispatchRequest {
    /// Session key (from `kv_context.session_id`, session header, or leading-token prefix hash).
    pub session_key: String,
    /// True when `session_key` was synthesized from leading prompt tokens (no explicit session ID
    /// or header). Guards against concurrent zero-hint sessions that share a common system prompt.
    pub is_synthetic_key: bool,
    /// Optional RL prompt group / routing key shared by sibling trajectories.
    pub group_key: Option<String>,
    /// Eligible healthy worker URLs (plain/prefill pool, excluding failed retry targets).
    pub candidates: Vec<String>,
    /// Baseline policy pick (used only as a tie-breaker when loads match).
    pub baseline_worker: String,
    /// Optional worker URL with verified Router Radix-tree L1 prefix hit (>= 50%), zero-hint safe.
    pub radix_l1_worker: Option<String>,
    /// Total sequence prompt tokens for working-set cohort token budgeting.
    pub sequence_tokens: u64,
    /// Whether the session or its shared prefix is known warm in shared L2 DRAM.
    pub shared_dram_warm: bool,
    /// Whether this request carries explicit `kv_context` eligible for lookahead prefetch.
    pub lookahead_eligible: bool,
}

/// Observable counters exported in `/v1/kv/capabilities`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct DispatchGateMetrics {
    pub immediate_grants: u64,
    pub queued_grants: u64,
    pub l1_hot_grants: u64,
    pub l2_warm_grants: u64,
    pub l3_cold_grants: u64,
    pub aged_promotions: u64,
    pub hard_aged_promotions: u64,
    pub work_conserving_grants: u64,
    pub lookahead_triggers: u64,
    pub canceled_waiters: u64,
    pub current_queued: usize,
    pub total_active: usize,
}

#[derive(Clone, Debug, Default)]
struct WorkerGateState {
    active_reqs: usize,
    active_tokens: u64,
    dispatched_tokens_total: u64,
    dispatched_turns_total: u64,
    last_aged_cold_grant_at: Option<Instant>,
    last_hard_aged_grant_at: Option<Instant>,
}

#[derive(Clone, Debug)]
struct SessionResidency {
    last_worker: String,
    group_key: Option<String>,
    last_tokens: u64,
    worker_tokens_at_finish: u64,
    last_finished_at: Option<Instant>,
    last_touched_at: Instant,
    in_flight: bool,
}

#[derive(Clone, Debug, Default)]
struct GroupResidency {
    /// worker_url -> (worker_dispatched_tokens_at_last_dispatch, last_seen_at)
    workers: BTreeMap<String, (u64, Instant)>,
}

struct QueuedWaiter {
    id: u64,
    session_key: String,
    group_key: Option<String>,
    candidates: Vec<String>,
    baseline_worker: String,
    preferred_l1_worker: Option<String>,
    base_tier: LocalityTier,
    in_cohort: bool,
    tokens: u64,
    enqueued_at: Instant,
    lookahead_eligible: bool,
    lookahead_fired: bool,
    grant_tx: Option<oneshot::Sender<String>>,
}

struct GateState {
    next_waiter_id: u64,
    workers: BTreeMap<String, WorkerGateState>,
    sessions: BTreeMap<String, SessionResidency>,
    groups: BTreeMap<String, GroupResidency>,
    waiters: VecDeque<QueuedWaiter>,
    metrics: DispatchGateMetrics,
}

impl GateState {
    fn new() -> Self {
        Self {
            next_waiter_id: 1,
            workers: BTreeMap::new(),
            sessions: BTreeMap::new(),
            groups: BTreeMap::new(),
            waiters: VecDeque::new(),
            metrics: DispatchGateMetrics::default(),
        }
    }

    fn worker_mut(&mut self, url: &str) -> &mut WorkerGateState {
        self.workers.entry(url.to_owned()).or_default()
    }

    fn worker_l1_capacity_tokens(
        &self,
        worker_url: &str,
        telemetry: &ClusterTelemetry,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> u64 {
        telemetry
            .worker(worker_url)
            .filter(|w| w.is_fresh(now))
            .and_then(|w| w.telemetry.gpu_kv_total_tokens)
            .filter(|&t| t >= 1024)
            .unwrap_or(config.dispatch_l1_token_window)
            .max(1024)
    }

    /// Model- and length-agnostic concurrency cap auto-scaled from BOTH live engine-reported
    /// `gpu_kv_total_tokens` (`l1_cap`) AND request sequence length (`req_tokens`):
    /// - For `req_tokens <= 65_536`: bit-identical to `p3e` (`262K -> 4` on `Qwen3-32B`,
    ///   `739K -> 11` on `Qwen3-30B-A3B`).
    /// - For ultra-long contexts (`req_tokens > 65_536`, e.g., `250K–512K` on `Qwen3-8B` with
    ///   `795K` L1): bounded monotonically by `(l1_cap / req_tokens).clamp(1, max_cap)` (`250K -> 3`,
    ///   `380K -> 2`, `512K -> 1`) so L1 is never oversubscribed by long requests.
    fn effective_base_cap(
        &self,
        worker_url: &str,
        req_tokens: u64,
        telemetry: &ClusterTelemetry,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> usize {
        let configured = config.dispatch_max_active_per_worker.max(1);
        let ref_window = config.dispatch_l1_token_window.max(1);
        let max_cap = 16usize.max(configured);
        let live_l1 = telemetry
            .worker(worker_url)
            .filter(|w| w.is_fresh(now))
            .and_then(|w| w.telemetry.gpu_kv_total_tokens)
            .filter(|&t| t >= 1024);
        let base_64k = match live_l1 {
            Some(l1) => {
                let scaled =
                    ((configured as u128).saturating_mul(l1 as u128)) / (ref_window as u128);
                (scaled as usize).clamp(configured, max_cap)
            }
            None => configured,
        };
        if req_tokens > 65_536 {
            let l1_cap = live_l1.unwrap_or(ref_window).max(1024);
            let tok_fit_cap = ((l1_cap / req_tokens) as usize).clamp(1, max_cap);
            base_64k.min(tok_fit_cap)
        } else {
            base_64k
        }
    }

    /// Classify request into `(LocalityTier, preferred_worker, is_active_cohort_member)`.
    fn classify_request(
        &self,
        req: &DispatchRequest,
        telemetry: &ClusterTelemetry,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> (LocalityTier, Option<String>, bool) {
        let cohort_ttl = Duration::from_millis(config.dispatch_cohort_idle_timeout_ms);

        // 1. Router Radix-tree verified L1 hit (works even with ZERO client hints).
        if let Some(radix_w) = req
            .radix_l1_worker
            .as_ref()
            .filter(|u| req.candidates.iter().any(|c| c == *u))
        {
            let kv_ok = telemetry
                .worker(radix_w)
                .filter(|w| w.is_fresh(now))
                .and_then(|w| w.telemetry.gpu_kv_usage_ratio)
                .is_none_or(|r| r < 0.95);
            if kv_ok {
                return (LocalityTier::L1Hot, Some(radix_w.clone()), true);
            }
        }

        // 2. Session residency: active cohort member if in flight or finished `< cohort_idle_timeout_ms`.
        if let Some(sess) = self.sessions.get(&req.session_key) {
            // For synthetic leading-token keys (zero-hint clients without session headers),
            // require sequential monotonic growth (`!in_flight && tokens >= last_tokens`) so
            // simultaneous cold sessions sharing a common system prompt never collide into cohort!
            let synthetic_collision =
                req.is_synthetic_key && (sess.in_flight || req.sequence_tokens < sess.last_tokens);
            let in_cohort = !synthetic_collision
                && (sess.in_flight
                    || sess
                        .last_finished_at
                        .is_some_and(|at| now.saturating_duration_since(at) <= cohort_ttl));
            if in_cohort && req.candidates.iter().any(|c| c == &sess.last_worker) {
                let l1_cap =
                    self.worker_l1_capacity_tokens(&sess.last_worker, telemetry, config, now);
                let l1_window = ((l1_cap as f64) * 0.85) as u64;
                let ws_tokens = self
                    .workers
                    .get(&sess.last_worker)
                    .map_or(0, |w| w.dispatched_tokens_total);
                let turnover = ws_tokens.saturating_sub(sess.worker_tokens_at_finish);
                let kv_ok = telemetry
                    .worker(&sess.last_worker)
                    .filter(|w| w.is_fresh(now))
                    .and_then(|w| w.telemetry.gpu_kv_usage_ratio)
                    .is_none_or(|r| r < 0.95);
                if turnover < l1_window && kv_ok {
                    return (LocalityTier::L1Hot, Some(sess.last_worker.clone()), true);
                }
                return (LocalityTier::L2Warm, Some(sess.last_worker.clone()), true);
            }
            if !synthetic_collision {
                if req.shared_dram_warm {
                    return (LocalityTier::L2Warm, Some(sess.last_worker.clone()), false);
                }
                return (LocalityTier::L3Cold, Some(sess.last_worker.clone()), false);
            }
        }

        // 3. RL prompt-group sibling locality: sibling of an active L1-hot group hits shared L1.
        if let Some(gid) = &req.group_key {
            if let Some(grp) = self.groups.get(gid) {
                let mut best_l1: Option<(&String, u64)> = None;
                for (w_url, &(tok_at_disp, seen_at)) in &grp.workers {
                    if !req.candidates.iter().any(|c| c == w_url) {
                        continue;
                    }
                    if now.saturating_duration_since(seen_at) > cohort_ttl {
                        continue;
                    }
                    let l1_cap = self.worker_l1_capacity_tokens(w_url, telemetry, config, now);
                    let l1_window = ((l1_cap as f64) * 0.85) as u64;
                    let ws_tokens = self
                        .workers
                        .get(w_url)
                        .map_or(0, |w| w.dispatched_tokens_total);
                    let turnover = ws_tokens.saturating_sub(tok_at_disp);
                    if turnover < l1_window
                        && best_l1.is_none_or(|(_, best_turn)| turnover < best_turn)
                    {
                        best_l1 = Some((w_url, turnover));
                    }
                }
                if let Some((w_url, _)) = best_l1 {
                    return (LocalityTier::L1Hot, Some(w_url.clone()), true);
                }
            }
        }

        if req.shared_dram_warm {
            return (LocalityTier::L2Warm, None, false);
        }
        (LocalityTier::L3Cold, None, false)
    }

    /// Total estimated distinct KV tokens owned by the active working-set cohort on `worker_url`
    /// (in-flight turns + sessions finished `< cohort_idle_timeout_ms` ago).
    /// Accounts for RadixAttention shared-prefix deduplication across siblings sharing a `group_key`.
    fn cohort_tokens_on(
        &self,
        worker_url: &str,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> u64 {
        let cohort_ttl = Duration::from_millis(config.dispatch_cohort_idle_timeout_ms);
        let mut ungrouped_tokens = 0u64;
        // group_key -> (max_tokens_in_group, sum_of_all_sibling_tokens)
        let mut group_stats: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
        for s in self.sessions.values() {
            if s.last_worker != worker_url {
                continue;
            }
            let active = s.in_flight
                || s.last_finished_at
                    .is_some_and(|at| now.saturating_duration_since(at) <= cohort_ttl);
            if !active {
                continue;
            }
            if let Some(gid) = s.group_key.as_deref().filter(|g| !g.is_empty()) {
                let entry = group_stats.entry(gid).or_insert((0, 0));
                entry.0 = entry.0.max(s.last_tokens);
                entry.1 = entry.1.saturating_add(s.last_tokens);
            } else {
                ungrouped_tokens = ungrouped_tokens.saturating_add(s.last_tokens);
            }
        }
        let grouped_tokens = group_stats.values().fold(0u64, |acc, &(max_t, sum_t)| {
            let sibling_divergence = sum_t.saturating_sub(max_t) / 4;
            acc.saturating_add(max_t).saturating_add(sibling_divergence)
        });
        ungrouped_tokens.saturating_add(grouped_tokens)
    }

    /// Auto-sized per-worker cohort token budget from live `gpu_kv_total_tokens` & L2 utilization.
    fn cohort_token_budget_on(
        &self,
        worker_url: &str,
        telemetry: &ClusterTelemetry,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> u64 {
        let l1_cap = self.worker_l1_capacity_tokens(worker_url, telemetry, config, now);
        let l2_util = telemetry.pressure(config, now).l2_utilization;
        // Keep active working-set cohort strictly inside live GPU L1 (`gpu_kv_total_tokens`)
        // to stay on the high-hit side of the L1 phase-transition cliff (1.10x when L2 < 0.80,
        // tightening to 0.95x under warm L2 DRAM).
        let mult = if l2_util < 0.80 { 1.10 } else { 0.95 };
        ((l1_cap as f64) * mult) as u64
    }

    /// Count recently finished L1-hot sessions in a short external tool wait (`<= grace_ms`).
    fn l1_sleeping_sessions_on(
        &self,
        worker_url: &str,
        telemetry: &ClusterTelemetry,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> usize {
        let grace = Duration::from_millis(config.dispatch_l1_sleeping_grace_ms);
        if grace.is_zero() {
            return 0;
        }
        let l1_cap = self.worker_l1_capacity_tokens(worker_url, telemetry, config, now);
        let l1_window = ((l1_cap as f64) * 0.85) as u64;
        let ws_tokens = self
            .workers
            .get(worker_url)
            .map_or(0, |w| w.dispatched_tokens_total);
        self.sessions
            .values()
            .filter(|s| {
                !s.in_flight
                    && s.last_worker == worker_url
                    && s.last_finished_at
                        .is_some_and(|at| now.saturating_duration_since(at) <= grace)
                    && ws_tokens.saturating_sub(s.worker_tokens_at_finish) < l1_window
            })
            .count()
    }

    fn hard_aged_pacing_ok(
        &self,
        worker_url: &str,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> bool {
        if config.dispatch_hard_aging_deadline_ms == 0 {
            return false;
        }
        let hard_deadline = config
            .dispatch_hard_aging_deadline_ms
            .max(config.dispatch_aging_deadline_ms)
            .max(100);
        let pacing_ms = HARD_AGED_PACING_MS.min(hard_deadline / 2);
        self.workers
            .get(worker_url)
            .and_then(|w| w.last_hard_aged_grant_at)
            .is_none_or(|at| now.saturating_duration_since(at) >= Duration::from_millis(pacing_ms))
    }

    /// Evaluate whether `worker_url` can admit a request right now.
    /// Returns `Some((used_aged_promotion, used_work_conserving, used_hard_aged))` if admissible.
    #[allow(clippy::too_many_arguments)]
    fn can_admit_on_worker(
        &self,
        worker_url: &str,
        tier: LocalityTier,
        in_cohort: bool,
        is_oldest_aged_cold: bool,
        is_oldest_hard_aged: bool,
        yield_for_hard_aged: bool,
        tokens: u64,
        is_exact_l1_worker: bool,
        telemetry: &ClusterTelemetry,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> Option<(bool, bool, bool)> {
        let ws = self.workers.get(worker_url);
        let active_reqs = ws.map_or(0, |w| w.active_reqs);
        let active_tokens = ws.map_or(0, |w| w.active_tokens);

        // Rule 1: Idle worker ALWAYS admits immediately (progress guarantee).
        if active_reqs == 0 {
            return Some((false, true, false));
        }

        let snap = telemetry.worker(worker_url).filter(|w| w.is_fresh(now));
        let gpu_kv_usage = snap
            .and_then(|w| w.telemetry.gpu_kv_usage_ratio)
            .unwrap_or(0.0);
        let offloads_in_flight = snap.map_or(0, |w| w.telemetry.linker_offloads_in_flight);
        let l1_cap = self.worker_l1_capacity_tokens(worker_url, telemetry, config, now);
        let base_cap = self.effective_base_cap(worker_url, tokens, telemetry, config, now);

        // Rule 2: Active Cohort Members (returning turns / active L1-hot RL siblings) bypass
        // cold-cohort gating so they hit GPU L1/L2 immediately and finish rapidly.
        // Yield slots at or above `base_cap` while a ready hard-aged waiter is queued on this
        // worker so a continuous L1Hot stream cannot starve the Tail SLA rescue past 85s.
        if in_cohort || tier == LocalityTier::L1Hot {
            if yield_for_hard_aged && active_reqs >= base_cap {
                return None;
            }
            if tier == LocalityTier::L1Hot {
                // Exact L1-hot worker reuses ~95% of existing KV blocks in-place and only needs
                // tiny delta allocation, so allow up to 0.94 GPU KV utilization before waiting.
                let l1_kv_cap = if is_exact_l1_worker { 0.94 } else { 0.88 };
                if active_reqs < base_cap.saturating_add(2)
                    && gpu_kv_usage < l1_kv_cap
                    && (is_exact_l1_worker
                        || active_tokens.saturating_add(tokens) <= ((l1_cap as f64) * 1.15) as u64)
                {
                    return Some((false, false, false));
                }
                return None;
            }
            // Cohort member returning from L2 DRAM.
            if active_reqs < base_cap
                && gpu_kv_usage < 0.84
                && offloads_in_flight < 12
                && active_tokens.saturating_add(tokens) <= ((l1_cap as f64) * 0.95) as u64
            {
                return Some((false, false, false));
            }
            return None;
        }

        // Rule 3: Non-Cohort / Cold admissions.
        // 3a. Work-conserving floor: scales proportionally with `effective_base_cap` (`3 / 2` on
        //     262K dense models, `5` on 739K MoE, `<= 2-3` on 250K-512K) so GPUs stay busy during
        //     tool waits while remaining strictly inside live GPU L1.
        let wc_floor = base_cap
            .min(if gpu_kv_usage < 0.72 {
                (base_cap / 2).max(3)
            } else {
                (base_cap / 2).max(2)
            })
            .max(1);
        if active_reqs < wc_floor
            && gpu_kv_usage < 0.85
            && active_tokens.saturating_add(tokens) <= l1_cap
        {
            return Some((false, true, false));
        }

        // 3b. Denning Working-Set Cohort headroom: admit new session into W's cohort only if
        //     the active cohort stays strictly inside live GPU L1 without offloading thrash.
        let cohort_tokens = self.cohort_tokens_on(worker_url, config, now);
        let cohort_budget = self.cohort_token_budget_on(worker_url, telemetry, config, now);
        let sleeping = self.l1_sleeping_sessions_on(worker_url, telemetry, config, now);
        if active_reqs < base_cap
            && gpu_kv_usage < 0.80
            && offloads_in_flight < 8
            && active_reqs.saturating_add(sleeping) <= base_cap
            && cohort_tokens.saturating_add(tokens) <= cohort_budget
        {
            return Some((false, false, false));
        }

        // 3c. Hard-Aging Tail SLA Guard: admit ONLY the SINGLE oldest non-cohort waiter past
        //     `dispatch_hard_aging_deadline_ms` (`85s`), preempting even L1Hot up to
        //     `active_reqs < base_cap + 1` and `gpu_kv_usage < 0.92`, paced strictly 1 every 8s
        //     per worker so p95/p99 TTFT stays bounded without collapsing the L1 cohort.
        if is_oldest_hard_aged
            && active_reqs < base_cap.saturating_add(1)
            && gpu_kv_usage < 0.92
            && self.hard_aged_pacing_ok(worker_url, config, now)
        {
            return Some((true, false, true));
        }

        // 3d. Soft one-at-a-time anti-starvation: admit ONLY the single oldest non-cohort waiter
        //     past `dispatch_aging_deadline_ms`, strictly bounded by `active_reqs < base_cap`,
        //     `gpu_kv_usage < 0.85`, live token fit (`active_tokens + tokens <= l1_cap`), and
        //     15s/worker pacing so aged rotations NEVER overflow GPU L1 on ultra-long contexts.
        if is_oldest_aged_cold
            && active_reqs < base_cap
            && gpu_kv_usage < 0.85
            && (active_reqs == 0 || active_tokens.saturating_add(tokens) <= l1_cap)
        {
            let pacing_ok = ws.and_then(|w| w.last_aged_cold_grant_at).is_none_or(|at| {
                now.saturating_duration_since(at)
                    >= Duration::from_millis(
                        AGED_COLD_PACING_MS.min(config.dispatch_aging_deadline_ms / 2),
                    )
            });
            if pacing_ok {
                return Some((true, false, false));
            }
        }

        None
    }

    /// Select the best eligible worker right now for a request/waiter, returning `None` if it should queue.
    #[allow(clippy::too_many_arguments)]
    fn pick_admissible_worker(
        &self,
        candidates: &[String],
        baseline_worker: &str,
        preferred_l1_worker: Option<&str>,
        tier: LocalityTier,
        in_cohort: bool,
        wait_ms: f64,
        is_oldest_aged_cold: bool,
        is_oldest_hard_aged: bool,
        ready_hard_aged_candidates: Option<&[String]>,
        tokens: u64,
        telemetry: &ClusterTelemetry,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> Option<(String, bool, bool, bool)> {
        if candidates.is_empty() {
            return None;
        }
        let worker_tele_queue = |w: &str| -> (usize, f64) {
            telemetry
                .worker(w)
                .filter(|snap| snap.is_fresh(now))
                .map(|snap| {
                    (
                        snap.telemetry.waiting_reqs as usize,
                        snap.telemetry.t_queue_est_ms.max(0.0),
                    )
                })
                .unwrap_or((0, 0.0))
        };
        let yields_on = |w: &str| -> bool {
            !is_oldest_hard_aged
                && ready_hard_aged_candidates.is_some_and(|cands| cands.iter().any(|c| c == w))
                && self.hard_aged_pacing_ok(w, config, now)
        };

        // Strongly prefer the exact L1-hot worker for Tier-0 turns unless live telemetry proves
        // it is heavily queued while a sibling worker has substantially lower queue wait
        // (delayed GPU binding / load-flip resilience via shared Mooncake DRAM).
        if tier == LocalityTier::L1Hot {
            if let Some(pref) = preferred_l1_worker {
                if candidates.iter().any(|c| c == pref) {
                    let pref_base_cap =
                        self.effective_base_cap(pref, tokens, telemetry, config, now);
                    let (pref_wait_reqs, pref_q_ms) = worker_tele_queue(pref);
                    let pref_overloaded_vs_sibling = (pref_q_ms >= 2_000.0
                        || pref_wait_reqs >= pref_base_cap)
                        && candidates.iter().any(|other| {
                            if other == pref {
                                return false;
                            }
                            let (_, other_q_ms) = worker_tele_queue(other);
                            other_q_ms + config.routing_switch_margin_ms.max(500.0) < pref_q_ms
                        });
                    if !pref_overloaded_vs_sibling {
                        if let Some((aged, wc, hard_aged)) = self.can_admit_on_worker(
                            pref,
                            tier,
                            in_cohort,
                            is_oldest_aged_cold,
                            is_oldest_hard_aged,
                            yields_on(pref),
                            tokens,
                            true,
                            telemetry,
                            config,
                            now,
                        ) {
                            return Some((pref.to_owned(), aged, wc, hard_aged));
                        }
                        // Briefly hold up to L1_AFFINITY_HOLD_MS for the exact L1-hot worker.
                        if wait_ms < L1_AFFINITY_HOLD_MS {
                            return None;
                        }
                    }
                }
            }
        }

        // Among all admissible candidates, pick the least-loaded worker (combining 0ms-lag
        // Router active_reqs with live engine waiting_reqs / t_queue_est_ms).
        candidates
            .iter()
            .filter_map(|w| {
                let is_l1 = tier == LocalityTier::L1Hot && preferred_l1_worker == Some(w.as_str());
                let (aged, wc, hard_aged) = self.can_admit_on_worker(
                    w,
                    tier,
                    in_cohort,
                    is_oldest_aged_cold,
                    is_oldest_hard_aged,
                    yields_on(w),
                    tokens,
                    is_l1,
                    telemetry,
                    config,
                    now,
                )?;
                let ws = self.workers.get(w.as_str());
                let active_reqs = ws.map_or(0, |s| s.active_reqs);
                let (tele_wait_reqs, tele_q_ms) = worker_tele_queue(w.as_str());
                let effective_reqs = active_reqs.max(tele_wait_reqs);
                let q_bucket_ms = (tele_q_ms / 100.0) as u64;
                let cohort_tok = self.cohort_tokens_on(w.as_str(), config, now);
                let not_baseline = usize::from(w.as_str() != baseline_worker);
                Some((
                    (
                        effective_reqs,
                        q_bucket_ms,
                        cohort_tok,
                        not_baseline,
                        w.as_str(),
                    ),
                    w.clone(),
                    aged,
                    wc,
                    hard_aged,
                ))
            })
            .min_by_key(|item| item.0)
            .map(|(_, url, aged, wc, hard_aged)| (url, aged, wc, hard_aged))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_grant(
        &mut self,
        worker_url: &str,
        session_key: &str,
        group_key: Option<&str>,
        tokens: u64,
        tier: LocalityTier,
        aged_out: bool,
        work_conserving: bool,
        hard_aged: bool,
        queued: bool,
        now: Instant,
    ) {
        let group_already_hot_on_worker = group_key
            .filter(|g| !g.is_empty())
            .and_then(|gid| self.groups.get(gid))
            .and_then(|g| g.workers.get(worker_url))
            .is_some_and(|&(_, seen)| {
                now.saturating_duration_since(seen) <= Duration::from_secs(45)
            });
        let l1_turnover_delta = if group_already_hot_on_worker {
            (tokens / 4).max(1)
        } else {
            tokens
        };
        let ws = self.worker_mut(worker_url);
        ws.active_reqs = ws.active_reqs.saturating_add(1);
        ws.active_tokens = ws.active_tokens.saturating_add(tokens);
        ws.dispatched_tokens_total = ws.dispatched_tokens_total.saturating_add(l1_turnover_delta);
        ws.dispatched_turns_total = ws.dispatched_turns_total.saturating_add(1);
        if aged_out {
            ws.last_aged_cold_grant_at = Some(now);
        }
        if hard_aged {
            ws.last_hard_aged_grant_at = Some(now);
        }
        let disp_total = ws.dispatched_tokens_total;

        if !session_key.is_empty() {
            if !self.sessions.contains_key(session_key)
                && self.sessions.len() >= MAX_TRACKED_SESSIONS
            {
                if let Some(oldest) = self
                    .sessions
                    .iter()
                    .filter(|(_, s)| !s.in_flight)
                    .min_by_key(|(_, s)| s.last_touched_at)
                    .map(|(k, _)| k.clone())
                {
                    self.sessions.remove(&oldest);
                }
            }
            let entry = self
                .sessions
                .entry(session_key.to_owned())
                .or_insert_with(|| SessionResidency {
                    last_worker: worker_url.to_owned(),
                    group_key: group_key.map(str::to_owned),
                    last_tokens: tokens,
                    worker_tokens_at_finish: disp_total,
                    last_finished_at: None,
                    last_touched_at: now,
                    in_flight: true,
                });
            entry.last_worker = worker_url.to_owned();
            if group_key.is_some() {
                entry.group_key = group_key.map(str::to_owned);
            }
            entry.last_tokens = tokens;
            entry.in_flight = true;
            entry.last_finished_at = None;
            entry.last_touched_at = now;
        }

        if let Some(gid) = group_key.filter(|g| !g.is_empty()) {
            if !self.groups.contains_key(gid) && self.groups.len() >= MAX_TRACKED_GROUPS {
                if let Some(first) = self.groups.keys().next().cloned() {
                    self.groups.remove(&first);
                }
            }
            self.groups
                .entry(gid.to_owned())
                .or_default()
                .workers
                .insert(worker_url.to_owned(), (disp_total, now));
        }

        if queued {
            self.metrics.queued_grants = self.metrics.queued_grants.saturating_add(1);
        } else {
            self.metrics.immediate_grants = self.metrics.immediate_grants.saturating_add(1);
        }
        match tier {
            LocalityTier::L1Hot => self.metrics.l1_hot_grants += 1,
            LocalityTier::L2Warm => self.metrics.l2_warm_grants += 1,
            LocalityTier::L3Cold => self.metrics.l3_cold_grants += 1,
        }
        if aged_out {
            self.metrics.aged_promotions += 1;
        }
        if hard_aged {
            self.metrics.hard_aged_promotions += 1;
        }
        if work_conserving {
            self.metrics.work_conserving_grants += 1;
        }
        self.sync_live_gauges();
    }

    fn release_slot(&mut self, worker_url: &str, session_key: &str, tokens: u64, now: Instant) {
        let mut disp_total = 0u64;
        if let Some(ws) = self.workers.get_mut(worker_url) {
            ws.active_reqs = ws.active_reqs.saturating_sub(1);
            ws.active_tokens = ws.active_tokens.saturating_sub(tokens);
            disp_total = ws.dispatched_tokens_total;
        }
        if let Some(sess) = self.sessions.get_mut(session_key) {
            sess.in_flight = false;
            sess.last_finished_at = Some(now);
            sess.last_touched_at = now;
            if sess.last_worker == worker_url {
                sess.worker_tokens_at_finish = disp_total;
            }
        }
        self.sync_live_gauges();
    }

    fn sync_live_gauges(&mut self) {
        self.metrics.current_queued = self.waiters.len();
        self.metrics.total_active = self.workers.values().map(|w| w.active_reqs).sum();
    }

    /// Priority score for a queued waiter (lower score dispatches FIRST).
    /// Returns `(score, wait_ms, soft_aged, hard_aged)`.
    fn waiter_priority_score(
        waiter: &QueuedWaiter,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> (f64, f64, bool, bool) {
        let wait_ms = now
            .saturating_duration_since(waiter.enqueued_at)
            .as_secs_f64()
            * 1000.0;
        let deadline = config.dispatch_aging_deadline_ms.max(100) as f64;
        let soft_aged = !waiter.in_cohort && wait_ms >= deadline;
        let hard_aged = config.dispatch_hard_aging_deadline_ms > 0 && {
            let hard_deadline = config
                .dispatch_hard_aging_deadline_ms
                .max(config.dispatch_aging_deadline_ms)
                .max(100) as f64;
            !waiter.in_cohort && wait_ms >= hard_deadline
        };
        let score = if hard_aged {
            // Strict top priority over even L1Hot arrivals once hard-aging SLA deadline hits.
            -1_000_000.0 - wait_ms
        } else {
            let base_penalty = match waiter.base_tier {
                LocalityTier::L1Hot => 0.0,
                LocalityTier::L2Warm if waiter.in_cohort => (deadline * 0.25).max(1.0),
                LocalityTier::L2Warm => (deadline * 0.60).max(1.0),
                LocalityTier::L3Cold => deadline,
            };
            base_penalty - wait_ms
        };
        (score, wait_ms, soft_aged, hard_aged)
    }

    /// Grant available slots to queued waiters in strict cache-resident + one-at-a-time aged order.
    /// Returns any newly promoted head-of-line non-L1Hot session keys eligible for lookahead prefetch.
    fn try_grant_waiters(
        &mut self,
        telemetry: &ClusterTelemetry,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> Vec<String> {
        self.waiters
            .retain(|w| w.grant_tx.as_ref().is_some_and(|tx| !tx.is_closed()));

        loop {
            if self.waiters.is_empty() {
                break;
            }
            // Identify the SINGLE oldest soft-aged waiter (`>= dispatch_aging_deadline_ms`) AND
            // the SINGLE oldest hard-aged waiter (`>= dispatch_hard_aging_deadline_ms`).
            let oldest_aged_cold_id: Option<u64> = self
                .waiters
                .iter()
                .filter_map(|w| {
                    let (_, _, soft_aged, _) = Self::waiter_priority_score(w, config, now);
                    soft_aged.then_some((w.enqueued_at, w.id))
                })
                .min()
                .map(|(_, id)| id);
            let oldest_hard_aged_id: Option<u64> = self
                .waiters
                .iter()
                .filter_map(|w| {
                    let (_, _, _, hard_aged) = Self::waiter_priority_score(w, config, now);
                    hard_aged.then_some((w.enqueued_at, w.id))
                })
                .min()
                .map(|(_, id)| id);
            let ready_hard_aged_cands: Option<Vec<String>> = oldest_hard_aged_id
                .and_then(|hid| self.waiters.iter().find(|w| w.id == hid))
                .map(|w| w.candidates.clone());

            let mut order: Vec<(usize, f64, f64, bool, bool, u64)> = self
                .waiters
                .iter()
                .enumerate()
                .map(|(idx, w)| {
                    let (score, wait_ms, _, _) = Self::waiter_priority_score(w, config, now);
                    let is_oldest_aged = oldest_aged_cold_id == Some(w.id);
                    let is_oldest_hard = oldest_hard_aged_id == Some(w.id);
                    (idx, score, wait_ms, is_oldest_aged, is_oldest_hard, w.id)
                })
                .collect();
            order.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.5.cmp(&b.5)));

            let mut granted_any = false;
            for (idx, _score, wait_ms, is_oldest_aged, is_oldest_hard, _id) in order {
                let chosen = {
                    let w = &self.waiters[idx];
                    self.pick_admissible_worker(
                        &w.candidates,
                        &w.baseline_worker,
                        w.preferred_l1_worker.as_deref(),
                        w.base_tier,
                        w.in_cohort,
                        wait_ms,
                        is_oldest_aged,
                        is_oldest_hard,
                        ready_hard_aged_cands.as_deref(),
                        w.tokens,
                        telemetry,
                        config,
                        now,
                    )
                };
                if let Some((worker_url, aged_used, wc_used, hard_aged_used)) = chosen {
                    let mut w = self.waiters.remove(idx).expect("valid waiter index");
                    if let Some(tx) = w.grant_tx.take() {
                        if tx.send(worker_url.clone()).is_ok() {
                            self.record_grant(
                                &worker_url,
                                &w.session_key,
                                w.group_key.as_deref(),
                                w.tokens,
                                w.base_tier,
                                aged_used,
                                wc_used,
                                hard_aged_used,
                                true,
                                now,
                            );
                            granted_any = true;
                            break;
                        }
                        self.metrics.canceled_waiters += 1;
                    }
                    granted_any = true;
                    break;
                }
            }
            if !granted_any {
                break;
            }
        }

        // Identify top-2 waiting non-L1Hot sessions eligible for head-of-line lookahead prefetch.
        let mut lookahead_sessions = Vec::new();
        if !self.waiters.is_empty() {
            let mut order: Vec<(usize, f64, u64)> = self
                .waiters
                .iter()
                .enumerate()
                .map(|(idx, w)| {
                    let (score, _, _, _) = Self::waiter_priority_score(w, config, now);
                    (idx, score, w.id)
                })
                .collect();
            order.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
            let mut non_l1_seen = 0usize;
            for (idx, _, _) in order {
                let w = &mut self.waiters[idx];
                if w.base_tier != LocalityTier::L1Hot {
                    non_l1_seen += 1;
                    if non_l1_seen <= 2 && w.lookahead_eligible && !w.lookahead_fired {
                        w.lookahead_fired = true;
                        self.metrics.lookahead_triggers += 1;
                        lookahead_sessions.push(w.session_key.clone());
                    }
                    if non_l1_seen >= 2 {
                        break;
                    }
                }
            }
        }

        self.sync_live_gauges();
        lookahead_sessions
    }
}

/// Optional callback invoked outside the gate mutex whenever head-of-line waiting sessions
/// become eligible for `p = 1.0` lookahead `PREFETCH_SEGMENT`.
pub type LookaheadHook = Arc<dyn Fn(String) + Send + Sync>;

/// Shared, thread-safe Router-side Working-Set Cohort Dispatch Gate.
pub struct DispatchGate {
    config: TokenOrchestratorConfig,
    telemetry_view: Arc<RwLock<ClusterTelemetry>>,
    lookahead_hook: Option<LookaheadHook>,
    state: Mutex<GateState>,
}

impl DispatchGate {
    pub fn new(
        config: TokenOrchestratorConfig,
        telemetry_view: Arc<RwLock<ClusterTelemetry>>,
        lookahead_hook: Option<LookaheadHook>,
    ) -> Self {
        Self {
            config,
            telemetry_view,
            lookahead_hook,
            state: Mutex::new(GateState::new()),
        }
    }

    pub fn metrics(&self) -> DispatchGateMetrics {
        self.state
            .lock()
            .map(|g| g.metrics.clone())
            .unwrap_or_default()
    }

    fn fire_lookahead(&self, sessions: Vec<String>) {
        if let Some(hook) = &self.lookahead_hook {
            for sid in sessions {
                hook(sid);
            }
        }
    }

    /// Acquire an execution permit for `req`, returning immediately on the fast path when
    /// admissible or awaiting in cache-resident + one-at-a-time aged order when busy.
    /// Fires head-of-line lookahead `PREFETCH_SEGMENT` triggers immediately BEFORE awaiting.
    pub async fn acquire(self: &Arc<Self>, req: DispatchRequest) -> Option<DispatchPermit> {
        if req.candidates.is_empty() {
            return None;
        }
        let now = Instant::now();
        let tele = self
            .telemetry_view
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();

        let (waiter_id, rx, lookahead_now) = {
            let mut st = self.state.lock().ok()?;
            let (tier, pref_l1, in_cohort) = st.classify_request(&req, &tele, &self.config, now);

            // Bypass queue immediately only when queue is empty OR this request strictly outranks
            // every queued waiter (e.g. L1-hot returning turn jumping ahead of cold waiters).
            let deadline = self.config.dispatch_aging_deadline_ms.max(100) as f64;
            let my_base = match tier {
                LocalityTier::L1Hot => 0.0,
                LocalityTier::L2Warm if in_cohort => (deadline * 0.25).max(1.0),
                LocalityTier::L2Warm => (deadline * 0.60).max(1.0),
                LocalityTier::L3Cold => deadline,
            };
            let outranks_queue = st.waiters.is_empty()
                || st.waiters.iter().all(|w| {
                    let (w_score, _, _, _) = GateState::waiter_priority_score(w, &self.config, now);
                    my_base < w_score
                });

            if outranks_queue {
                if let Some((worker_url, aged_used, wc_used, hard_aged_used)) = st
                    .pick_admissible_worker(
                        &req.candidates,
                        &req.baseline_worker,
                        pref_l1.as_deref(),
                        tier,
                        in_cohort,
                        0.0,
                        false,
                        false,
                        None,
                        req.sequence_tokens,
                        &tele,
                        &self.config,
                        now,
                    )
                {
                    st.record_grant(
                        &worker_url,
                        &req.session_key,
                        req.group_key.as_deref(),
                        req.sequence_tokens,
                        tier,
                        aged_used,
                        wc_used,
                        hard_aged_used,
                        false,
                        now,
                    );
                    return Some(DispatchPermit {
                        gate: Arc::clone(self),
                        worker_url,
                        session_key: req.session_key,
                        tokens: req.sequence_tokens,
                        active: true,
                    });
                }
            }

            let id = st.next_waiter_id;
            st.next_waiter_id = st.next_waiter_id.saturating_add(1);
            let (tx, rx) = oneshot::channel();
            st.waiters.push_back(QueuedWaiter {
                id,
                session_key: req.session_key.clone(),
                group_key: req.group_key.clone(),
                candidates: req.candidates.clone(),
                baseline_worker: req.baseline_worker.clone(),
                preferred_l1_worker: pref_l1,
                base_tier: tier,
                in_cohort,
                tokens: req.sequence_tokens,
                enqueued_at: now,
                lookahead_eligible: req.lookahead_eligible,
                lookahead_fired: false,
                grant_tx: Some(tx),
            });
            let lookahead = st.try_grant_waiters(&tele, &self.config, now);
            (id, rx, lookahead)
        };

        // Fire lookahead prefetch BEFORE awaiting so promotion overlaps with Router queue wait!
        self.fire_lookahead(lookahead_now);

        let mut guard = WaiterCancelGuard {
            gate: Arc::clone(self),
            waiter_id,
            session_key: req.session_key.clone(),
            tokens: req.sequence_tokens,
            rx: Some(rx),
            completed: false,
        };
        let worker_url = guard.rx.take()?.await.ok()?;
        guard.completed = true;
        Some(DispatchPermit {
            gate: Arc::clone(self),
            worker_url,
            session_key: req.session_key,
            tokens: req.sequence_tokens,
            active: true,
        })
    }

    /// Re-evaluate queued waiters on telemetry updates or periodic 250ms planner ticks.
    pub fn poke_waiters(&self, telemetry: &ClusterTelemetry) {
        let now = Instant::now();
        let lookahead = {
            let Ok(mut st) = self.state.lock() else {
                return;
            };
            if st.waiters.is_empty() {
                return;
            }
            st.try_grant_waiters(telemetry, &self.config, now)
        };
        self.fire_lookahead(lookahead);
    }

    /// Immediately reclaim cohort & L1 sleeping reservation when a session finishes or cancels.
    pub fn on_session_finished(&self, session_id: &str) {
        let now = Instant::now();
        let tele = self
            .telemetry_view
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let lookahead = {
            let Ok(mut st) = self.state.lock() else {
                return;
            };
            st.sessions.remove(session_id);
            st.try_grant_waiters(&tele, &self.config, now)
        };
        self.fire_lookahead(lookahead);
    }

    /// Reset all L1 residency & group tracking across an RL `weight_update` boundary.
    pub fn on_weight_update(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.sessions.clear();
            st.groups.clear();
        }
    }

    fn release_permit(&self, worker_url: &str, session_key: &str, tokens: u64) {
        let now = Instant::now();
        let tele = self
            .telemetry_view
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let lookahead = {
            let Ok(mut st) = self.state.lock() else {
                return;
            };
            st.release_slot(worker_url, session_key, tokens, now);
            st.try_grant_waiters(&tele, &self.config, now)
        };
        self.fire_lookahead(lookahead);
    }

    fn cancel_waiter(
        &self,
        waiter_id: u64,
        session_key: &str,
        tokens: u64,
        mut rx: Option<oneshot::Receiver<String>>,
    ) {
        let now = Instant::now();
        let tele = self
            .telemetry_view
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let lookahead = {
            let Ok(mut st) = self.state.lock() else {
                return;
            };
            let before = st.waiters.len();
            st.waiters.retain(|w| w.id != waiter_id);
            if st.waiters.len() < before {
                st.metrics.canceled_waiters += 1;
                st.sync_live_gauges();
                return;
            }
            if let Some(mut recv) = rx.take() {
                if let Ok(worker_url) = recv.try_recv() {
                    st.release_slot(&worker_url, session_key, tokens, now);
                    st.metrics.canceled_waiters += 1;
                    st.try_grant_waiters(&tele, &self.config, now)
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            }
        };
        self.fire_lookahead(lookahead);
    }
}

struct WaiterCancelGuard {
    gate: Arc<DispatchGate>,
    waiter_id: u64,
    session_key: String,
    tokens: u64,
    rx: Option<oneshot::Receiver<String>>,
    completed: bool,
}

impl Drop for WaiterCancelGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.gate.cancel_waiter(
                self.waiter_id,
                &self.session_key,
                self.tokens,
                self.rx.take(),
            );
        }
    }
}

/// RAII execution permit held for the full lifetime of an in-flight worker request
/// (prefill + streaming decode). Dropping immediately frees the worker slot and wakes
/// the next highest-priority waiter.
pub struct DispatchPermit {
    gate: Arc<DispatchGate>,
    worker_url: String,
    session_key: String,
    tokens: u64,
    active: bool,
}

impl DispatchPermit {
    pub fn worker_url(&self) -> &str {
        &self.worker_url
    }
}

impl Drop for DispatchPermit {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.gate
                .release_permit(&self.worker_url, &self.session_key, self.tokens);
        }
    }
}

/// Fast deterministic 64-bit FNV-1a session fingerprint from leading prompt tokens
/// so zero-hint clients (no `kv_context`, no session header) still get L1-hot locality.
pub fn zero_hint_prefix_session_key(tokens: &[u32]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &tok in tokens.iter().take(64) {
        hash ^= u64::from(tok);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("pfx-{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::WorkerTelemetry;

    fn make_gate(
        max_active: usize,
        aging_ms: u64,
        hook: Option<LookaheadHook>,
    ) -> (Arc<DispatchGate>, Arc<RwLock<ClusterTelemetry>>) {
        let cfg = TokenOrchestratorConfig {
            enabled: true,
            dispatch_gate_enabled: true,
            dispatch_max_active_per_worker: max_active,
            dispatch_aging_deadline_ms: aging_ms,
            dispatch_cohort_idle_timeout_ms: 45_000,
            dispatch_l1_sleeping_grace_ms: 4_000,
            dispatch_l1_token_window: 262_144,
            ..Default::default()
        };
        let tele = Arc::new(RwLock::new(ClusterTelemetry::new()));
        let gate = Arc::new(DispatchGate::new(cfg, Arc::clone(&tele), hook));
        (gate, tele)
    }

    fn req(sid: &str, workers: &[&str], tokens: u64) -> DispatchRequest {
        DispatchRequest {
            session_key: sid.into(),
            is_synthetic_key: false,
            group_key: None,
            candidates: workers.iter().map(|s| (*s).into()).collect(),
            baseline_worker: workers[0].into(),
            radix_l1_worker: None,
            sequence_tokens: tokens,
            shared_dram_warm: false,
            lookahead_eligible: true,
        }
    }

    #[tokio::test]
    async fn cohort_returning_l1_turn_fast_tracks_and_triggers_lookahead_for_queued_cold() {
        let lookaheads = Arc::new(Mutex::new(Vec::<String>::new()));
        let la_clone = Arc::clone(&lookaheads);
        let hook: LookaheadHook = Arc::new(move |sid| {
            la_clone.lock().unwrap().push(sid);
        });
        let (gate, _tele) = make_gate(2, 60_000, Some(hook));

        // Session s-hot enters cohort on w0 and finishes Turn 1.
        let p_hot1 = gate
            .acquire(req("s-hot", &["http://w0"], 65_536))
            .await
            .unwrap();
        assert_eq!(p_hot1.worker_url(), "http://w0");
        drop(p_hot1);

        // Fill w0 base_cap (2 active cold requests).
        let p_c1 = gate
            .acquire(req("s-c1", &["http://w0"], 65_536))
            .await
            .unwrap();
        let p_c2 = gate
            .acquire(req("s-c2", &["http://w0"], 65_536))
            .await
            .unwrap();

        // Queue cold s-c3: blocks behind active cohort AND fires head-of-line lookahead BEFORE await!
        let g_c3 = Arc::clone(&gate);
        let h_c3 = tokio::spawn(async move {
            g_c3.acquire(req("s-c3", &["http://w0"], 65_536))
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(gate.metrics().current_queued, 1);
        assert_eq!(lookaheads.lock().unwrap().as_slice(), &["s-c3".to_string()]);

        // s-hot returns for Turn 2 -> active cohort L1Hot -> jumps ahead of queued s-c3!
        let p_hot2 = tokio::time::timeout(
            Duration::from_millis(200),
            gate.acquire(req("s-hot", &["http://w0"], 70_000)),
        )
        .await
        .expect("L1-hot returning cohort turn must fast-track ahead of queued cold request")
        .unwrap();
        assert_eq!(p_hot2.worker_url(), "http://w0");
        assert!(gate.metrics().l1_hot_grants >= 1);

        // Finishing s-hot & releasing active slots immediately admits queued s-c3!
        drop(p_hot2);
        gate.on_session_finished("s-hot");
        drop(p_c1);
        drop(p_c2);
        let p_c3 = tokio::time::timeout(Duration::from_millis(200), h_c3)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(p_c3.worker_url(), "http://w0");
        drop(p_c3);
        assert_eq!(gate.metrics().total_active, 0);
        assert_eq!(gate.metrics().current_queued, 0);
    }

    #[tokio::test]
    async fn one_at_a_time_anti_starvation_prevents_simultaneous_cold_flood() {
        let (gate, tele) = make_gate(4, 120, None);
        {
            let mut t = tele.write().unwrap();
            t.update_worker(
                "http://w0",
                "pool",
                WorkerTelemetry {
                    dram_occupancy: 0.82,
                    gpu_kv_usage_ratio: Some(0.81), // blocks normal cold (<0.80), allows 1 aged (<0.85)
                    gpu_kv_total_tokens: Some(262_144),
                    ..Default::default()
                },
                None,
                Instant::now(),
            );
        }
        // Occupy 2 active slots (work-conserving floor satisfied; base_cap=3 for 80K tokens,
        // and 80K + 80K + 80K = 240K <= 262K L1 so 1 aged waiter fits cleanly inside L1).
        let p1 = gate
            .acquire(req("s1", &["http://w0"], 80_000))
            .await
            .unwrap();
        let p2 = gate
            .acquire(req("s2", &["http://w0"], 80_000))
            .await
            .unwrap();

        // Queue TWO cold sessions; both cross the 120ms deadline together.
        let g3 = Arc::clone(&gate);
        let h3 = tokio::spawn(async move {
            g3.acquire(req("s-cold-1", &["http://w0"], 80_000))
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(10)).await;
        let g4 = Arc::clone(&gate);
        let h4 = tokio::spawn(async move {
            g4.acquire(req("s-cold-2", &["http://w0"], 80_000))
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(140)).await;

        let snap = tele.read().unwrap().clone();
        gate.poke_waiters(&snap);

        // STRICTLY the single oldest cold waiter (s-cold-1) is promoted first; s-cold-2 stays paced!
        let p3 = tokio::time::timeout(Duration::from_millis(150), h3)
            .await
            .expect("oldest aged cold waiter must be promoted")
            .unwrap();
        assert_eq!(p3.worker_url(), "http://w0");
        assert_eq!(gate.metrics().aged_promotions, 1);
        assert_eq!(gate.metrics().current_queued, 1);

        drop(p3);
        drop(p1);
        drop(p2);
        let p4 = tokio::time::timeout(Duration::from_millis(200), h4)
            .await
            .unwrap()
            .unwrap();
        drop(p4);
        assert_eq!(gate.metrics().total_active, 0);
    }

    #[tokio::test]
    async fn canceled_waiter_never_leaks_slots_and_zero_hint_prefix_hash_is_stable() {
        let (gate, _tele) = make_gate(2, 60_000, None);
        let p1 = gate
            .acquire(req("s1", &["http://w0"], 32_768))
            .await
            .unwrap();
        let p2 = gate
            .acquire(req("s2", &["http://w0"], 32_768))
            .await
            .unwrap();

        let g_abort = Arc::clone(&gate);
        let h_abort = tokio::spawn(async move {
            g_abort
                .acquire(req("s-abort", &["http://w0"], 32_768))
                .await
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(gate.metrics().current_queued, 1);
        h_abort.abort();
        let _ = h_abort.await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(gate.metrics().current_queued, 0);
        assert!(gate.metrics().canceled_waiters >= 1);

        drop(p1);
        drop(p2);
        assert_eq!(gate.metrics().total_active, 0);

        let k1 = zero_hint_prefix_session_key(&(0..128).collect::<Vec<u32>>());
        let k2 = zero_hint_prefix_session_key(&(0..256).collect::<Vec<u32>>());
        let k3 = zero_hint_prefix_session_key(&(1..129).collect::<Vec<u32>>());
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
    }

    #[tokio::test]
    async fn hard_aged_cold_waiter_preempts_l1_hot_stream_one_at_a_time() {
        let cfg = TokenOrchestratorConfig {
            enabled: true,
            dispatch_gate_enabled: true,
            dispatch_max_active_per_worker: 2,
            dispatch_aging_deadline_ms: 80,
            dispatch_hard_aging_deadline_ms: 140,
            dispatch_cohort_idle_timeout_ms: 45_000,
            dispatch_l1_sleeping_grace_ms: 4_000,
            dispatch_l1_token_window: 262_144,
            ..Default::default()
        };
        let tele = Arc::new(RwLock::new(ClusterTelemetry::new()));
        let gate = Arc::new(DispatchGate::new(cfg, Arc::clone(&tele), None));

        // 1. Establish `s-hot` inside the active L1 cohort on w0.
        let p_hot0 = gate
            .acquire(req("s-hot", &["http://w0"], 65_536))
            .await
            .unwrap();
        drop(p_hot0);

        // 2. Fill base_cap (2 active slots) and raise GPU KV to 0.87 (blocks normal cold <0.80,
        //    work-conserving <0.85, AND soft-aged <0.85; allows ONLY hard-aged <0.92 & L1Hot <0.94).
        let p1 = gate
            .acquire(req("s1", &["http://w0"], 80_000))
            .await
            .unwrap();
        let p2 = gate
            .acquire(req("s2", &["http://w0"], 80_000))
            .await
            .unwrap();
        {
            let mut t = tele.write().unwrap();
            t.update_worker(
                "http://w0",
                "pool",
                WorkerTelemetry {
                    dram_occupancy: 0.80,
                    gpu_kv_usage_ratio: Some(0.87),
                    gpu_kv_total_tokens: Some(262_144),
                    ..Default::default()
                },
                None,
                Instant::now(),
            );
        }

        // 3. Queue two cold waiters; wait past hard-aging deadline (140ms).
        let g_c1 = Arc::clone(&gate);
        let h_c1 = tokio::spawn(async move {
            g_c1.acquire(req("s-hard-1", &["http://w0"], 65_536))
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(15)).await;
        let g_c2 = Arc::clone(&gate);
        let h_c2 = tokio::spawn(async move {
            g_c2.acquire(req("s-hard-2", &["http://w0"], 65_536))
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(150)).await;

        // 4. Returning L1Hot arrival MUST NOT bypass `s-hard-1`: instead `s-hard-1` (SINGLE oldest
        //    hard-aged waiter) preempts immediately at active_reqs == base_cap (2 < base_cap+1=3),
        //    while `s-hard-2` stays strictly gated behind pacing so L1Hot resumes right after!
        let p_hot1 = tokio::time::timeout(
            Duration::from_millis(200),
            gate.acquire(req("s-hot", &["http://w0"], 70_000)),
        )
        .await
        .expect("L1Hot resumes once the single hard-aged waiter is paced")
        .unwrap();
        let p_c1 = tokio::time::timeout(Duration::from_millis(150), h_c1)
            .await
            .expect("single oldest hard-aged cold waiter must preempt at base_cap")
            .unwrap();
        assert_eq!(p_c1.worker_url(), "http://w0");
        assert_eq!(gate.metrics().hard_aged_promotions, 1);
        assert_eq!(
            gate.metrics().current_queued,
            1,
            "second cold waiter must stay paced behind L1 cohort"
        );

        // Drain all active permits so s-hard-2 finishes cleanly.
        drop(p_hot1);
        drop(p_c1);
        drop(p1);
        drop(p2);
        let p_c2 = tokio::time::timeout(Duration::from_millis(200), h_c2)
            .await
            .unwrap()
            .unwrap();
        drop(p_c2);
        assert_eq!(gate.metrics().total_active, 0);
        assert_eq!(gate.metrics().current_queued, 0);
    }

    #[tokio::test]
    async fn effective_base_cap_scales_with_live_gpu_l1_capacity_for_moe_models() {
        let cfg = TokenOrchestratorConfig {
            enabled: true,
            dispatch_gate_enabled: true,
            ..Default::default()
        };
        let tele = Arc::new(RwLock::new(ClusterTelemetry::new()));
        {
            let mut t = tele.write().unwrap();
            t.update_worker(
                "http://moe-w0",
                "pool",
                WorkerTelemetry {
                    dram_occupancy: 0.45,
                    gpu_kv_usage_ratio: Some(0.51),
                    gpu_kv_total_tokens: Some(739_456), // Qwen3-30B-A3B 2xTP2 live L1
                    ..Default::default()
                },
                None,
                Instant::now(),
            );
            t.update_worker(
                "http://dense-w0",
                "pool",
                WorkerTelemetry {
                    dram_occupancy: 0.45,
                    gpu_kv_usage_ratio: Some(0.51),
                    gpu_kv_total_tokens: Some(262_144), // Qwen3-32B 2xTP2 live L1
                    ..Default::default()
                },
                None,
                Instant::now(),
            );
        }
        let gate = Arc::new(DispatchGate::new(cfg.clone(), Arc::clone(&tele), None));
        {
            let st = gate.state.lock().unwrap();
            let snap = tele.read().unwrap();
            let now = Instant::now();
            assert_eq!(
                st.effective_base_cap("http://moe-w0", 58_000, &snap, &cfg, now),
                11
            );
            assert_eq!(
                st.effective_base_cap("http://dense-w0", 58_000, &snap, &cfg, now),
                4
            );
        }

        // Under low pressure on 739K MoE (gpu_kv_usage=0.51), all 11 concurrent 58K requests
        // admit immediately with zero artificial throttling!
        let mut permits = Vec::new();
        for i in 0..11 {
            let p = tokio::time::timeout(
                Duration::from_millis(100),
                gate.acquire(req(&format!("moe-s{i}"), &["http://moe-w0"], 58_000)),
            )
            .await
            .expect("MoE must admit full 11-slot L1 concurrency with zero queuing")
            .unwrap();
            permits.push(p);
        }
        assert_eq!(gate.metrics().total_active, 11);
        assert_eq!(gate.metrics().current_queued, 0);

        // 12th cold request exceeds effective_base_cap (11) and queues cleanly!
        let g12 = Arc::clone(&gate);
        let h12 = tokio::spawn(async move {
            g12.acquire(req("moe-s11", &["http://moe-w0"], 58_000))
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(gate.metrics().current_queued, 1);

        drop(permits);
        let p12 = tokio::time::timeout(Duration::from_millis(200), h12)
            .await
            .unwrap()
            .unwrap();
        drop(p12);
        assert_eq!(gate.metrics().total_active, 0);
        assert_eq!(gate.metrics().current_queued, 0);
    }

    #[tokio::test]
    async fn default_hard_aging_disabled_preserves_l1_cohort_without_preemption() {
        let cfg = TokenOrchestratorConfig {
            enabled: true,
            dispatch_gate_enabled: true,
            dispatch_max_active_per_worker: 2,
            dispatch_aging_deadline_ms: 100,
            ..Default::default()
        };
        assert_eq!(cfg.dispatch_hard_aging_deadline_ms, 0);
        let tele = Arc::new(RwLock::new(ClusterTelemetry::new()));
        let gate = Arc::new(DispatchGate::new(cfg, Arc::clone(&tele), None));

        let p_hot0 = gate
            .acquire(req("s-hot", &["http://w0"], 65_536))
            .await
            .unwrap();
        drop(p_hot0);

        let p1 = gate
            .acquire(req("s1", &["http://w0"], 80_000))
            .await
            .unwrap();
        let p2 = gate
            .acquire(req("s2", &["http://w0"], 80_000))
            .await
            .unwrap();
        {
            let mut t = tele.write().unwrap();
            t.update_worker(
                "http://w0",
                "pool",
                WorkerTelemetry {
                    dram_occupancy: 0.80,
                    gpu_kv_usage_ratio: Some(0.87),
                    gpu_kv_total_tokens: Some(262_144),
                    ..Default::default()
                },
                None,
                Instant::now(),
            );
        }

        let g_c1 = Arc::clone(&gate);
        let h_c1 = tokio::spawn(async move {
            g_c1.acquire(req("s-cold-wait", &["http://w0"], 65_536))
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(160)).await;

        // With default hard_aging=0, L1Hot still fast-tracks cleanly while cold waiter stays
        // strictly gated behind base_cap (never preempting L1Hot or triggering hard-aged promotion).
        let p_hot1 = tokio::time::timeout(
            Duration::from_millis(150),
            gate.acquire(req("s-hot", &["http://w0"], 70_000)),
        )
        .await
        .expect("L1Hot must not be preempted when hard aging is disabled")
        .unwrap();
        assert_eq!(gate.metrics().hard_aged_promotions, 0);
        assert_eq!(gate.metrics().current_queued, 1);

        drop(p_hot1);
        drop(p1);
        drop(p2);
        let p_c1 = tokio::time::timeout(Duration::from_millis(200), h_c1)
            .await
            .unwrap()
            .unwrap();
        drop(p_c1);
        assert_eq!(gate.metrics().total_active, 0);
        assert_eq!(gate.metrics().current_queued, 0);
    }

    #[tokio::test]
    async fn effective_base_cap_and_soft_aging_respect_ultra_long_250k_token_fit() {
        let cfg = TokenOrchestratorConfig {
            enabled: true,
            dispatch_gate_enabled: true,
            dispatch_aging_deadline_ms: 100,
            ..Default::default()
        };
        let tele = Arc::new(RwLock::new(ClusterTelemetry::new()));
        {
            let mut t = tele.write().unwrap();
            t.update_worker(
                "http://long-w0",
                "pool",
                WorkerTelemetry {
                    dram_occupancy: 0.70,
                    gpu_kv_usage_ratio: Some(0.65),
                    gpu_kv_total_tokens: Some(795_000), // Qwen3-8B 2xTP2 live L1
                    ..Default::default()
                },
                None,
                Instant::now(),
            );
        }
        let gate = Arc::new(DispatchGate::new(cfg.clone(), Arc::clone(&tele), None));
        {
            let st = gate.state.lock().unwrap();
            let snap = tele.read().unwrap();
            let now = Instant::now();
            assert_eq!(
                st.effective_base_cap("http://long-w0", 250_000, &snap, &cfg, now),
                3
            );
            assert_eq!(
                st.effective_base_cap("http://long-w0", 380_000, &snap, &cfg, now),
                2
            );
            assert_eq!(
                st.effective_base_cap("http://long-w0", 512_000, &snap, &cfg, now),
                1
            );
            assert_eq!(
                st.effective_base_cap("http://long-w0", 64_000, &snap, &cfg, now),
                12
            );
        }

        // Admit 3 concurrent 250K requests (`active_tokens = 750K <= 795K` L1).
        let p1 = gate
            .acquire(req("long-1", &["http://long-w0"], 250_000))
            .await
            .unwrap();
        let p2 = gate
            .acquire(req("long-2", &["http://long-w0"], 250_000))
            .await
            .unwrap();
        let p3 = gate
            .acquire(req("long-3", &["http://long-w0"], 250_000))
            .await
            .unwrap();
        assert_eq!(gate.metrics().total_active, 3);

        // 4th 250K request (`750K + 250K = 1,000K > 795K`) MUST stay queued even AFTER
        // crossing the 100ms soft-aging deadline (never overflowing L1!).
        let g4 = Arc::clone(&gate);
        let h4 = tokio::spawn(async move {
            g4.acquire(req("long-4", &["http://long-w0"], 250_000))
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(140)).await;
        let snap = tele.read().unwrap().clone();
        gate.poke_waiters(&snap);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(
            gate.metrics().current_queued,
            1,
            "aged 4th 250K request must wait cleanly instead of overflowing 795K L1"
        );
        assert_eq!(gate.metrics().total_active, 3);

        // Releasing 1 active 250K slot drops active_tokens to 500K (500K + 250K = 750K <= 795K)
        // and immediately admits the aged 4th 250K request!
        drop(p1);
        let p4 = tokio::time::timeout(Duration::from_millis(200), h4)
            .await
            .expect("aged 250K waiter must admit once 250K L1 headroom opens")
            .unwrap();
        drop(p2);
        drop(p3);
        drop(p4);
        assert_eq!(gate.metrics().total_active, 0);
        assert_eq!(gate.metrics().current_queued, 0);
    }
}
