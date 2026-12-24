// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! TokenOrchestrator v2 runtime orchestration:
//! - Telemetry ingestion & lock-free `SharedRuntimeView` / `FeedbackSnapshot` publishing
//! - Hybrid segment slicing & Past `TIER_POLICY` / `RELEASE_SEGMENT` generation
//! - Rolling Future `tau`-conditioned `PREFETCH_SEGMENT` / `CANCEL_PREFETCH` scheduling
//! - Present L3-congestion `RECOMPUTE_ADVICE` & RL `suppress_l3_write` / `weight_update`

use super::*;
use crate::{
    estimator::{EstimateQuery, ToolWaitEstimator},
    feedback::FeedbackSnapshot,
    planner::{
        compute_worker_recompute_advice, decide_tier_policy, evaluate_prefetch_admission,
        SegmentPrefetchDecision,
    },
    segment::{
        slice_hybrid_segments, Segment, SegmentKind, SemanticBoundaries, SharedPrefixTracker,
    },
    telemetry::ClusterTelemetry,
};
use std::collections::VecDeque;

const MAX_V2_OUTBOX: usize = 256;
const UNSHARED_PROMO_CHURN_WINDOW: Duration = Duration::from_secs(60);
/// Maximum fraction of cluster Mooncake DRAM that unshared (`shared_refs == 1`) proactive
/// promotions may consume per 60s window while DRAM is operating inside the warm eviction band.
const MAX_UNSHARED_PROMO_DRAM_FRAC_PER_MIN: f64 = 0.03;

/// Target peer selection policy for an automated v2 ZMQ hint.
#[derive(Clone, Debug)]
pub(super) enum V2Target {
    /// Exact worker owning this local action (e.g. `RECOMPUTE_ADVICE`, `PREFETCH_SEGMENT`, local `TIER_POLICY`).
    ExactWorker(String),
    /// Fan out to every registered peer in `domain` (e.g. `TIER_POLICY(scope="pool")`).
    AllInDomain,
}

/// A queued TokenOrchestrator v2 ZMQ delivery, isolated from legacy user `operations`.
pub(super) struct V2DeliveryItem {
    pub domain: Domain,
    pub target: V2Target,
    pub session_id: String,
    pub action: Hint,
    pub pages: Vec<String>,
    pub segment_id: Option<String>,
    pub token_range: Option<[u64; 2]>,
    pub tier_policy: Option<TierPolicyPayload>,
    pub release: Option<ReleasePayload>,
    pub prefetch: Option<PrefetchPayload>,
    pub cancel_token: Option<String>,
    pub recompute: Option<RecomputeAdvicePayload>,
    /// True only for speculative unshared (`shared_refs == 1`) promotions subject to the
    /// rolling DRAM churn budget (charged strictly on actual SSD `submitted_bytes > 0` in `complete_v2`).
    pub is_unshared_promo: bool,
    pub deadline: Instant,
}

pub(super) struct InflightV2 {
    pub action: Hint,
    pub session_id: String,
    pub segment_id: Option<String>,
    pub cancel_token: Option<String>,
    pub bytes: u64,
    pub is_unshared_promo: bool,
    pub sent_at: Instant,
    pub deadline: Instant,
}

/// Active session state tracked by TokenOrchestrator (O(active sessions)).
#[derive(Clone, Debug)]
pub(super) struct ManagedSession {
    pub identity: SessionIdentity,
    pub domain: Domain,
    pub last_worker: String,
    pub group_id: Option<String>,
    pub tool_name: Option<String>,
    pub compaction_watermark_tokens: Option<u64>,
    pub fork_point_tokens: Option<u64>,
    pub rl_group_remaining: Option<u32>,
    pub ideal_tool_wait_s: Option<f64>,
    pub ideal_is_final_turn: Option<bool>,
    pub waiting_since: Option<Instant>,
    pub last_turn_finished_at: Option<Instant>,
    pub policy_revision: u64,
    /// Segment IDs already prefetched during the current tool wait (dedup within one gap).
    pub prefetched_this_wait: BTreeSet<String>,
    /// Active cancel tokens for in-flight/queued prefetches belonging to this session.
    pub active_cancel_tokens: Vec<(String, Domain, String)>,
}

#[derive(Default, serde::Serialize)]
pub(super) struct V2Metrics {
    pub tier_policy_sent: u64,
    pub release_segment_sent: u64,
    pub prefetch_segment_sent: u64,
    pub cancel_prefetch_sent: u64,
    pub recompute_advice_sent: u64,
    pub telemetry_frames: u64,
    pub rl_suppress_l3_events: u64,
    pub rl_weight_updates: u64,
    pub soft_pin_budget_downgrades: u64,
    pub prefetch_skip_reasons: BTreeMap<String, u64>,
}

pub(super) struct OrchestratorV2 {
    pub prefixes: SharedPrefixTracker,
    pub estimator: ToolWaitEstimator,
    pub telemetry: ClusterTelemetry,
    pub sessions: BTreeMap<String, ManagedSession>,
    pub outbox: VecDeque<V2DeliveryItem>,
    pub inflight: BTreeMap<String, InflightV2>,
    pub last_recompute_decision: BTreeMap<String, (RecomputeDecision, u64, Instant)>,
    /// Active soft-pinned segments (`segment_id -> (bytes, expires_at)`) enforcing the strict
    /// `max_soft_pin_dram_ratio` (default 45%) cluster DRAM cap.
    pub active_soft_pins: BTreeMap<String, (u64, Instant)>,
    /// Rolling 60s window of unshared (`shared_refs == 1`) proactive promotion bytes so FIFO
    /// churn under warm L2 stays bounded near natural eviction baseline.
    pub recent_unshared_promotions: VecDeque<(Instant, u64)>,
    pub metrics: V2Metrics,
    pub last_planner_tick: Instant,
}

impl OrchestratorV2 {
    pub fn new(config: &OrchestrationConfig) -> Self {
        let cfg = &config.token_orchestrator;
        Self {
            prefixes: SharedPrefixTracker::new(),
            estimator: ToolWaitEstimator::new(cfg.estimator_window_size, cfg.allow_ideal_timing),
            telemetry: ClusterTelemetry::new(),
            sessions: BTreeMap::new(),
            outbox: VecDeque::new(),
            inflight: BTreeMap::new(),
            last_recompute_decision: BTreeMap::new(),
            active_soft_pins: BTreeMap::new(),
            recent_unshared_promotions: VecDeque::new(),
            metrics: V2Metrics::default(),
            last_planner_tick: Instant::now(),
        }
    }

    pub fn unshared_promo_bytes_in_window(&mut self, now: Instant) -> u64 {
        while self
            .recent_unshared_promotions
            .front()
            .is_some_and(|&(at, _)| now.saturating_duration_since(at) > UNSHARED_PROMO_CHURN_WINDOW)
        {
            self.recent_unshared_promotions.pop_front();
        }
        self.recent_unshared_promotions
            .iter()
            .fold(0u64, |acc, &(_, b)| acc.saturating_add(b))
    }

    pub fn record_unshared_promo(&mut self, now: Instant, bytes: u64) {
        self.recent_unshared_promotions.push_back((now, bytes));
    }

    pub fn prune_soft_pins(&mut self, now: Instant) -> u64 {
        self.active_soft_pins.retain(|_, &mut (_, exp)| exp > now);
        self.active_soft_pins
            .values()
            .fold(0u64, |acc, (bytes, _)| acc.saturating_add(*bytes))
    }

    pub fn active_soft_pin_bytes(&self, now: Instant) -> u64 {
        self.active_soft_pins
            .values()
            .filter(|&&(_, exp)| exp > now)
            .fold(0u64, |acc, (bytes, _)| acc.saturating_add(*bytes))
    }

    pub fn record_prefetch_skip(&mut self, reason: &str) {
        *self
            .metrics
            .prefetch_skip_reasons
            .entry(reason.to_owned())
            .or_insert(0) += 1;
    }

    pub fn enqueue(&mut self, item: V2DeliveryItem) {
        if self.outbox.len() >= MAX_V2_OUTBOX {
            // Preserve releases and cancellations ahead of speculative background prefetches.
            if item.action == Hint::PrefetchSegment {
                return;
            }
            if let Some(pos) = self
                .outbox
                .iter()
                .position(|existing| existing.action == Hint::PrefetchSegment)
            {
                self.outbox.remove(pos);
            } else {
                self.outbox.pop_front();
            }
        }
        self.outbox.push_back(item);
    }
}

impl Actor {
    /// Publish latest telemetry, hot prefixes, and feedback header into `SharedRuntimeView`
    /// so HTTP routing, DispatchGate, and response headers read it in O(1) without touching Actor.
    pub(super) fn sync_shared_view(&self) {
        let now = Instant::now();
        let snapshot =
            FeedbackSnapshot::build(&self.v2.telemetry, &self.config.token_orchestrator, now);
        if let Ok(mut guard) = self.shared.write() {
            guard.feedback = snapshot;
            guard.telemetry = self.v2.telemetry.clone();
        }
        if let Ok(mut tv) = self.telemetry_view.write() {
            *tv = self.v2.telemetry.clone();
        }
    }

    pub(super) fn handle_telemetry(
        &mut self,
        worker_url: String,
        pool: String,
        telemetry: WorkerTelemetry,
        capabilities: Option<ReceiverCapabilities>,
    ) {
        let now = Instant::now();
        self.v2.metrics.telemetry_frames += 1;
        let had_high_eviction = telemetry.dram_eviction_bytes_delta > 0
            && telemetry.dram_occupancy >= self.config.token_orchestrator.l2_high_water;
        self.v2
            .telemetry
            .update_worker(&worker_url, &pool, telemetry, capabilities, now);

        if had_high_eviction {
            // Mark long waiting sessions on this worker as candidates for L3-evicted feedback advice.
            let max_evicted = self.config.token_orchestrator.max_evicted_sessions;
            for (sid, sess) in &self.v2.sessions {
                if sess.last_worker == worker_url
                    && sess
                        .waiting_since
                        .is_some_and(|w| now.saturating_duration_since(w) > Duration::from_secs(10))
                {
                    self.v2
                        .telemetry
                        .mark_session_evicted(sid.clone(), max_evicted);
                }
            }
        }

        if self.config.token_orchestrator.enabled {
            self.maybe_emit_worker_recompute_advice(&worker_url, now);
            self.gate.poke_waiters(&self.v2.telemetry);
        }
        self.sync_shared_view();
    }

    fn maybe_emit_worker_recompute_advice(&mut self, worker_url: &str, now: Instant) {
        let Ok(domain) = self.domain(worker_url) else {
            return;
        };
        if self
            .transport
            .select_exact_worker(&domain, Hint::RecomputeAdvice, worker_url)
            .is_none()
        {
            return;
        }
        let Some(advice) = compute_worker_recompute_advice(
            worker_url,
            &self.v2.telemetry,
            &self.config.token_orchestrator,
            now,
        ) else {
            return;
        };
        let max_tok = advice.max_recompute_tokens.unwrap_or(0);
        let renew_interval = Duration::from_millis((advice.ttl_ms / 2).max(1_000));
        let changed = match self.v2.last_recompute_decision.get(worker_url) {
            None => advice.decision == RecomputeDecision::SkipL3Read,
            Some((prev_dec, prev_tok, sent_at)) => {
                *prev_dec != advice.decision
                    || (advice.decision == RecomputeDecision::SkipL3Read
                        && ((*prev_tok as i64 - max_tok as i64).unsigned_abs() >= 512
                            || now.saturating_duration_since(*sent_at) >= renew_interval))
            }
        };
        if !changed {
            return;
        }
        self.v2
            .last_recompute_decision
            .insert(worker_url.to_owned(), (advice.decision, max_tok, now));
        self.v2.enqueue(V2DeliveryItem {
            domain,
            target: V2Target::ExactWorker(worker_url.to_owned()),
            session_id: String::new(),
            action: Hint::RecomputeAdvice,
            pages: Vec::new(),
            segment_id: None,
            token_range: None,
            tier_policy: None,
            release: None,
            prefetch: None,
            cancel_token: None,
            recompute: Some(advice),
            is_unshared_promo: false,
            deadline: now + Duration::from_millis(self.config.rpc_timeout_ms),
        });
    }

    /// Bounded execution deadline for paced `PREFETCH_SEGMENT` hints (`10-45s` headroom so
    /// Linker's token-bucket `PrefetchScheduler` doesn't prematurely expire paced chunks while
    /// yielding to active on-demand reads).
    fn prefetch_deadline_ms(&self, t_use_ms: f64) -> u64 {
        let max_budget = self.config.operation_ttl_ms.clamp(10_000, 45_000);
        (t_use_ms.max(15_000.0) as u64).clamp(10_000, max_budget)
    }

    /// Hook called from `Actor::routed` when `token_orchestrator.enabled == true`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn on_route_v2(
        &mut self,
        task: &SessionIdentity,
        context: &KvContext,
        worker: &str,
        domain: &Domain,
        tokens: &[u32],
        salt: Option<&str>,
        at: Instant,
    ) {
        if !self.config.token_orchestrator.enabled {
            return;
        }
        let cfg = self.config.token_orchestrator.clone();
        let page_size = domain.page_size.max(1);
        let page_sz_usize = page_size as usize;
        let aligned_len = tokens.len() / page_sz_usize * page_sz_usize;
        if aligned_len == 0 {
            return;
        }
        let page_hashes =
            crate::session_index::storage_pages(&tokens[..aligned_len], page_sz_usize, salt);
        if page_hashes.is_empty() {
            return;
        }

        let sid = &task.session_id;
        let worker_t_queue_ms = self
            .v2
            .telemetry
            .worker(worker)
            .map(|w| w.est_queue_wait_ms(0, 0, &cfg, at))
            .unwrap_or(0.0);
        // 1. If session was waiting between turns, record observed tool-wait duration `G`.
        let mut prev_worker_switched: Option<(String, Domain)> = None;
        let mut pending_cancels: Vec<(String, Domain, String)> = Vec::new();
        if let Some(existing) = self.v2.sessions.get_mut(sid) {
            if let Some(finished_at) = existing.last_turn_finished_at.or(existing.waiting_since) {
                let gap_ms = at.saturating_duration_since(finished_at).as_secs_f64() * 1000.0;
                self.v2.estimator.observe_wait(
                    sid,
                    context
                        .tool_name
                        .as_deref()
                        .or(existing.tool_name.as_deref()),
                    context.group_id.as_deref().or(existing.group_id.as_deref()),
                    gap_ms,
                );
            }
            if existing.last_worker != worker {
                prev_worker_switched =
                    Some((existing.last_worker.clone(), existing.domain.clone()));
            }
            // Only cancel in-flight speculative prefetches if the worker queue is short and
            // on-demand load will start immediately; when queued behind a deep backlog, let
            // already-dispatched SharedDram prefetches finish warming Mooncake DRAM.
            if worker_t_queue_ms < 2_000.0 {
                pending_cancels = std::mem::take(&mut existing.active_cancel_tokens);
                existing.prefetched_this_wait.clear();
            }
            existing.waiting_since = None;
        }

        for (cancel_tok, dom, w_url) in pending_cancels {
            if self
                .transport
                .select(&dom, Hint::CancelPrefetch, &w_url)
                .is_some()
            {
                self.v2.enqueue(V2DeliveryItem {
                    domain: dom,
                    target: V2Target::ExactWorker(w_url),
                    session_id: sid.clone(),
                    action: Hint::CancelPrefetch,
                    pages: Vec::new(),
                    segment_id: None,
                    token_range: None,
                    tier_policy: None,
                    release: None,
                    prefetch: None,
                    cancel_token: Some(cancel_tok),
                    recompute: None,
                    is_unshared_promo: false,
                    deadline: at + Duration::from_millis(self.config.rpc_timeout_ms),
                });
            }
        }

        // Capture prior cached prefix length before slicing the new turn so queued-arrival
        // prefetch only promotes segments already backed in Mooncake DRAM/SSD.
        let prev_end_token = self
            .v2
            .prefixes
            .segments_for(task)
            .last()
            .map_or(0, |s| s.end_token);

        // 2. Detect semantic boundaries (system prompt / fork / compaction) + slice into Hybrid Segments.
        let max_sys_pages = (cfg.system_prompt_max_tokens / page_sz_usize).max(1);
        let shared_pages =
            self.v2
                .prefixes
                .detect_shared_prefix_pages(task, &page_hashes, max_sys_pages);
        let parent_fork_tokens = context
            .fork_parent_session_id
            .as_deref()
            .and_then(|parent_sid| self.v2.sessions.get(parent_sid))
            .and_then(|parent| {
                self.v2
                    .prefixes
                    .segments_for(&parent.identity)
                    .last()
                    .map(|s| s.end_token)
            });

        let existing_fork = self.v2.sessions.get(sid).and_then(|s| s.fork_point_tokens);
        let existing_compaction = self
            .v2
            .sessions
            .get(sid)
            .and_then(|s| s.compaction_watermark_tokens);

        let boundaries = SemanticBoundaries {
            system_prompt_end_tokens: shared_pages.map(|p| p as u64 * page_size),
            fork_point_tokens: parent_fork_tokens.or(existing_fork),
            compaction_watermark_tokens: context
                .compaction_watermark_tokens
                .or(existing_compaction),
        };
        let raw_segments = slice_hybrid_segments(
            &page_hashes,
            page_size,
            &boundaries,
            cfg.segment_chunk_tokens,
            cfg.bytes_per_token,
        );
        let (segments, superseded_exclusive) = self.v2.prefixes.update_session(task, raw_segments);

        // 3. Emit local-only RELEASE_SEGMENT for truly superseded exclusive pages (e.g. branch
        // reset). Page-level refcounting in SharedPrefixTracker already filters out all live
        // pages from monotonically growing turns; keep `evict_from_store: false` here so live
        // store objects are ONLY removed on explicit session termination or compaction.
        for dead in &superseded_exclusive {
            self.v2.active_soft_pins.remove(&dead.segment_id);
        }
        if self
            .transport
            .select(domain, Hint::ReleaseSegment, worker)
            .is_some()
        {
            for dead in superseded_exclusive {
                if dead.page_hashes.is_empty() {
                    continue;
                }
                let token_range = dead.token_range();
                self.v2.enqueue(V2DeliveryItem {
                    domain: domain.clone(),
                    target: V2Target::ExactWorker(worker.to_owned()),
                    session_id: sid.clone(),
                    action: Hint::ReleaseSegment,
                    pages: dead.page_hashes,
                    segment_id: Some(dead.segment_id),
                    token_range: Some(token_range),
                    tier_policy: None,
                    release: Some(ReleasePayload {
                        reason: if context.compaction_watermark_tokens.is_some() {
                            ReleaseReason::Compacted
                        } else {
                            ReleaseReason::BranchDead
                        },
                        cancel_inflight_prefetch: true,
                        evict_from_store: false,
                    }),
                    prefetch: None,
                    cancel_token: None,
                    recompute: None,
                    is_unshared_promo: false,
                    deadline: at + Duration::from_millis(self.config.rpc_timeout_ms),
                });
            }
        }

        // If worker switched, notify old worker to release worker-local protections cleanly.
        if let Some((old_worker, old_domain)) = prev_worker_switched {
            if self
                .transport
                .select_exact_worker(&old_domain, Hint::ReleaseSegment, &old_worker)
                .is_some()
            {
                self.v2.enqueue(V2DeliveryItem {
                    domain: old_domain,
                    target: V2Target::ExactWorker(old_worker),
                    session_id: sid.clone(),
                    action: Hint::ReleaseSegment,
                    pages: Vec::new(),
                    segment_id: None,
                    token_range: None,
                    tier_policy: None,
                    release: Some(ReleasePayload {
                        reason: ReleaseReason::WorkerSwitch,
                        cancel_inflight_prefetch: true,
                        evict_from_store: false,
                    }),
                    prefetch: None,
                    cancel_token: None,
                    recompute: None,
                    is_unshared_promo: false,
                    deadline: at + Duration::from_millis(self.config.rpc_timeout_ms),
                });
            }
        }

        // 4. Update ManagedSession and SharedRuntimeView (for Joint Routing + Feedback hot_prefixes).
        let entry = self
            .v2
            .sessions
            .entry(sid.clone())
            .or_insert_with(|| ManagedSession {
                identity: task.clone(),
                domain: domain.clone(),
                last_worker: worker.to_owned(),
                group_id: context.group_id.clone(),
                tool_name: context.tool_name.clone(),
                compaction_watermark_tokens: boundaries.compaction_watermark_tokens,
                fork_point_tokens: boundaries.fork_point_tokens,
                rl_group_remaining: context.remaining_group_trajectories,
                ideal_tool_wait_s: context.ideal_tool_wait_s,
                ideal_is_final_turn: context.ideal_is_final_turn,
                waiting_since: None,
                last_turn_finished_at: None,
                policy_revision: 0,
                prefetched_this_wait: BTreeSet::new(),
                active_cancel_tokens: Vec::new(),
            });
        entry.identity = task.clone();
        entry.domain = domain.clone();
        entry.last_worker = worker.to_owned();
        if context.group_id.is_some() {
            entry.group_id = context.group_id.clone();
        }
        if context.tool_name.is_some() {
            entry.tool_name = context.tool_name.clone();
        }
        entry.compaction_watermark_tokens = boundaries.compaction_watermark_tokens;
        entry.fork_point_tokens = boundaries.fork_point_tokens;
        entry.rl_group_remaining = context.remaining_group_trajectories;
        entry.ideal_tool_wait_s = context.ideal_tool_wait_s;
        entry.ideal_is_final_turn = context.ideal_is_final_turn;
        entry.policy_revision = entry.policy_revision.saturating_add(1);
        let policy_rev = entry.policy_revision;
        let group_id_clone = entry.group_id.clone();
        let tool_name_clone = entry.tool_name.clone();
        let rl_rem = entry.rl_group_remaining;
        let ideal_wait = entry.ideal_tool_wait_s;
        let ideal_final = entry.ideal_is_final_turn;

        // Mark session/group warm in shared L2 & clear evicted status upon active reuse.
        self.v2.telemetry.clear_session_evicted(sid);
        if let Some(gid) = &group_id_clone {
            self.v2
                .telemetry
                .mark_hot_prefix(gid.clone(), at, cfg.max_hot_prefixes);
        } else if segments.iter().any(|s| s.shared_refs >= 2) {
            self.v2
                .telemetry
                .mark_hot_prefix(sid.clone(), at, cfg.max_hot_prefixes);
        }
        if let Ok(mut guard) = self.shared.write() {
            guard
                .session_last_worker
                .insert(sid.clone(), (worker.to_owned(), at));
            guard.warm_dram_keys.insert(sid.clone(), at);
            if let Some(gid) = &group_id_clone {
                guard.warm_dram_keys.insert(gid.clone(), at);
                guard
                    .group_workers
                    .entry(gid.clone())
                    .or_default()
                    .insert(worker.to_owned());
            }
        }

        // If RL Harness signals `weight_update_imminent`, engage pool-wide `suppress_l3_write`.
        if context.weight_update_imminent == Some(true)
            && self.v2.telemetry.suppress_l3_until.is_none_or(|u| u <= at)
        {
            self.trigger_suppress_l3_write(cfg.max_pin_ttl_ms, "rl_weight_update_imminent", at);
        }

        // 5. Past: emit write-time `TIER_POLICY` per segment (Mooncake 0.3.14 applies SoftPinAction
        // via ReplicateConfig on write-through, so signaling at route-time is maximally effective!).
        if self
            .transport
            .select_exact_worker(domain, Hint::TierPolicy, worker)
            .is_some()
        {
            let wait_est = self.v2.estimator.estimate(&EstimateQuery {
                session_id: sid,
                tool_name: tool_name_clone.as_deref(),
                group_id: group_id_clone.as_deref(),
                elapsed_ms: 0.0,
                rl_group_remaining: rl_rem,
                ideal_tool_wait_s: ideal_wait,
                ideal_is_final_turn: ideal_final,
            });
            self.emit_tier_policies_for_segments(
                sid, worker, domain, &segments, &wait_est, policy_rev, at,
            );
        }

        // 6. Present (queued-arrival prefetch): when a returning session or shared-prefix
        // request arrives into a worker compute queue (`T_tool_rem = 0, p = 1.0, T_use = T_queue`),
        // evaluate the same 3 admission inequalities to promote up to 4 historical segments
        // into SharedDram ahead of GPU execution (turning 6-10s SSD stalls into ~0.3s DRAM loads).
        if self
            .transport
            .select(domain, Hint::PrefetchSegment, worker)
            .is_some()
        {
            let session_total_tokens = segments.last().map_or(0, |s| s.end_token);
            let arrived_wait = crate::estimator::WaitEstimate {
                will_return: true,
                remaining_ms: 0.0,
                confidence: 1.0,
                survivor_samples: 1,
                source: crate::estimator::EstimateSource::Session,
            };
            let is_rl_high_conf = group_id_clone.is_some() && rl_rem.unwrap_or(0) > 0;
            let already_prefetched = self
                .v2
                .sessions
                .get(sid)
                .map(|s| s.prefetched_this_wait.clone())
                .unwrap_or_default();
            let pressure_now = self.v2.telemetry.pressure(&cfg, at);
            // Under warm DRAM near the eviction watermark, limit unshared queued-arrival
            // promotions to at most 1 leading prefix segment so we stay inside post-eviction
            // headroom without cascading extra FIFO eviction cycles; allow up to 4 segments
            // when DRAM has clear headroom or for shared prefixes (`shared_refs >= 2`).
            let warm_eviction_band =
                pressure_now.l2_utilization >= (cfg.l2_high_water - 0.06).max(cfg.l2_low_water);
            let max_unshared_on_arrival = if warm_eviction_band { 1usize } else { 4usize };
            let unshared_promo_cap_bytes = if cfg.shadow_cost_gating_enabled
                && warm_eviction_band
                && pressure_now.cluster_dram_capacity_bytes > 0
            {
                Some(
                    (pressure_now.cluster_dram_capacity_bytes as f64
                        * MAX_UNSHARED_PROMO_DRAM_FRAC_PER_MIN) as u64,
                )
            } else {
                None
            };
            let recent_unshared_bytes = self.v2.unshared_promo_bytes_in_window(at);
            let mut admitted_on_arrival = 0usize;
            let mut admitted_unshared = 0usize;
            for seg in &segments {
                if admitted_on_arrival >= 4 {
                    break;
                }
                let is_shared = seg.shared_refs >= 2;
                if !is_shared && admitted_unshared >= max_unshared_on_arrival {
                    continue;
                }
                if seg.kind == SegmentKind::CompactedHistory
                    || already_prefetched.contains(&seg.segment_id)
                    || (seg.end_token > prev_end_token && !is_shared)
                {
                    continue;
                }
                if !is_shared
                    && unshared_promo_cap_bytes.is_some_and(|cap| recent_unshared_bytes >= cap)
                {
                    self.v2.record_prefetch_skip("unshared_promo_churn_budget");
                    continue;
                }
                let cancel_token = format!("pf-arr-{sid}-{policy_rev}-{}", seg.start_token);
                match evaluate_prefetch_admission(
                    seg,
                    session_total_tokens,
                    &arrived_wait,
                    worker,
                    0,
                    is_rl_high_conf,
                    cancel_token.clone(),
                    &self.v2.telemetry,
                    &cfg,
                    at,
                ) {
                    SegmentPrefetchDecision::Admit(payload) => {
                        let target_workers = self
                            .transport
                            .workers_in_domain(domain, Hint::PrefetchSegment);
                        let chosen_worker = self
                            .v2
                            .telemetry
                            .least_busy_prefetch_worker(&target_workers, at)
                            .cloned()
                            .unwrap_or_else(|| worker.to_owned());
                        if let Some(live_sess) = self.v2.sessions.get_mut(sid) {
                            live_sess
                                .prefetched_this_wait
                                .insert(seg.segment_id.clone());
                            live_sess.active_cancel_tokens.push((
                                cancel_token,
                                domain.clone(),
                                chosen_worker.clone(),
                            ));
                        }
                        let deadline_ms = self.prefetch_deadline_ms(worker_t_queue_ms);
                        self.v2.enqueue(V2DeliveryItem {
                            domain: domain.clone(),
                            target: V2Target::ExactWorker(chosen_worker),
                            session_id: sid.clone(),
                            action: Hint::PrefetchSegment,
                            pages: seg.page_hashes.clone(),
                            segment_id: Some(seg.segment_id.clone()),
                            token_range: Some(seg.token_range()),
                            tier_policy: None,
                            release: None,
                            prefetch: Some(payload),
                            cancel_token: None,
                            recompute: None,
                            is_unshared_promo: !is_shared,
                            deadline: at + Duration::from_millis(deadline_ms),
                        });
                        admitted_on_arrival += 1;
                        if !is_shared {
                            admitted_unshared += 1;
                        }
                    }
                    SegmentPrefetchDecision::FallbackRecompute { .. } => {
                        self.v2.record_prefetch_skip("arrival_fallback_recompute");
                    }
                    SegmentPrefetchDecision::DeferTooEarly { .. } => {
                        self.v2.record_prefetch_skip("arrival_defer_too_early");
                    }
                    SegmentPrefetchDecision::Skip { reason } => {
                        self.v2.record_prefetch_skip(reason);
                    }
                }
            }
        }
        self.sync_shared_view();
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_tier_policies_for_segments(
        &mut self,
        session_id: &str,
        worker: &str,
        domain: &Domain,
        segments: &[Segment],
        wait_est: &crate::estimator::WaitEstimate,
        revision: u64,
        now: Instant,
    ) {
        let cfg = self.config.token_orchestrator.clone();
        let session_total_tokens = segments.last().map_or(0, |s| s.end_token);
        let mut pinned_bytes = self.v2.prune_soft_pins(now);
        let cluster_dram_cap = self
            .v2
            .telemetry
            .pressure(&cfg, now)
            .cluster_dram_capacity_bytes;
        let pin_budget_bytes = if cluster_dram_cap > 0 {
            (cluster_dram_cap as f64 * cfg.max_soft_pin_dram_ratio) as u64
        } else {
            // Conservative cap before first Master capacity scrape (32 GiB).
            32u64 << 30
        };
        for seg in segments {
            let mut policy = decide_tier_policy(
                seg,
                session_total_tokens,
                wait_est,
                worker,
                revision,
                &self.v2.telemetry,
                &cfg,
                now,
            );
            // Enforce strict cluster-wide soft-pin DRAM cap (<= max_soft_pin_dram_ratio,
            // default 45%) so soft-pins never starve active turns or trigger Mooncake NO_SPACE.
            if policy.mode == TierMode::PreferDram {
                let already_pinned = self.v2.active_soft_pins.contains_key(&seg.segment_id);
                let is_shared_prefix = matches!(
                    seg.kind,
                    SegmentKind::SharedSystem | SegmentKind::SharedAncestor
                );
                let fits_budget = already_pinned
                    || pinned_bytes.saturating_add(seg.bytes) <= pin_budget_bytes
                    || (is_shared_prefix
                        && pinned_bytes.saturating_add(seg.bytes)
                            <= (pin_budget_bytes as f64 * 1.15) as u64);
                if fits_budget {
                    let expires_at = now + Duration::from_millis(policy.ttl_ms);
                    if !already_pinned {
                        pinned_bytes = pinned_bytes.saturating_add(seg.bytes);
                    }
                    self.v2
                        .active_soft_pins
                        .insert(seg.segment_id.clone(), (seg.bytes, expires_at));
                } else {
                    policy.mode = TierMode::Normal;
                    self.v2.metrics.soft_pin_budget_downgrades += 1;
                }
            } else if policy.mode == TierMode::DeprioritizeL2 {
                if let Some((old_bytes, _)) = self.v2.active_soft_pins.remove(&seg.segment_id) {
                    pinned_bytes = pinned_bytes.saturating_sub(old_bytes);
                }
            }
            // Skip no-op `Normal` policies to keep ZMQ control traffic minimal (< 1% overhead).
            if policy.mode == TierMode::Normal {
                continue;
            }
            self.v2.enqueue(V2DeliveryItem {
                domain: domain.clone(),
                target: V2Target::ExactWorker(worker.to_owned()),
                session_id: session_id.to_owned(),
                action: Hint::TierPolicy,
                pages: seg.page_hashes.clone(),
                segment_id: Some(seg.segment_id.clone()),
                token_range: Some(seg.token_range()),
                tier_policy: Some(policy),
                release: None,
                prefetch: None,
                cancel_token: None,
                recompute: None,
                is_unshared_promo: false,
                deadline: now + Duration::from_millis(self.config.rpc_timeout_ms),
            });
        }
    }

    /// Head-of-line `p = 1.0` lookahead prefetch triggered by `DispatchGate` BEFORE a queued
    /// returning session's worker slot opens, overlapping SSD->SharedDram promotion with Router wait.
    /// Exempt from speculative `unshared_promo_churn_budget` because this request is already queued.
    pub(super) fn on_lookahead_prefetch_v2(&mut self, session_id: &str) {
        if !self.config.token_orchestrator.enabled {
            return;
        }
        let Some(sess) = self.v2.sessions.get(session_id).cloned() else {
            return;
        };
        let segments = self.v2.prefixes.segments_for(&sess.identity);
        if segments.is_empty() {
            return;
        }
        if self
            .transport
            .select(&sess.domain, Hint::PrefetchSegment, &sess.last_worker)
            .is_none()
        {
            return;
        }
        let now = Instant::now();
        let cfg = self.config.token_orchestrator.clone();
        let session_total_tokens = segments.last().map_or(0, |s| s.end_token);
        let worker_t_queue_ms = self
            .v2
            .telemetry
            .worker(&sess.last_worker)
            .map(|w| w.est_queue_wait_ms(0, 0, &cfg, now))
            .unwrap_or(0.0);
        // Request is waiting in the Router DispatchGate queue (not yet counted in worker
        // `waiting_reqs`), so supply a conservative 4s Router-wait horizon for Inequality 1a.
        let lookahead_wait = crate::estimator::WaitEstimate {
            will_return: true,
            remaining_ms: worker_t_queue_ms.max(4_000.0),
            confidence: 1.0,
            survivor_samples: 1,
            source: crate::estimator::EstimateSource::Session,
        };
        let is_rl_high_conf = sess.group_id.is_some() && sess.rl_group_remaining.unwrap_or(0) > 0;
        let mut admitted = 0usize;
        for seg in segments {
            if admitted >= 2 {
                break;
            }
            if seg.kind == SegmentKind::CompactedHistory
                || sess.prefetched_this_wait.contains(&seg.segment_id)
            {
                continue;
            }
            let cancel_token = format!(
                "pf-la-{}-{}-{}",
                session_id,
                seg.start_token,
                self.serial + 1
            );
            match evaluate_prefetch_admission(
                &seg,
                session_total_tokens,
                &lookahead_wait,
                &sess.last_worker,
                0,
                is_rl_high_conf,
                cancel_token.clone(),
                &self.v2.telemetry,
                &cfg,
                now,
            ) {
                SegmentPrefetchDecision::Admit(mut payload) => {
                    payload.priority_class = PrefetchPriorityClass::High;
                    let target_workers = self
                        .transport
                        .workers_in_domain(&sess.domain, Hint::PrefetchSegment);
                    let chosen_worker = self
                        .v2
                        .telemetry
                        .least_busy_prefetch_worker(&target_workers, now)
                        .cloned()
                        .unwrap_or_else(|| sess.last_worker.clone());
                    if let Some(live_sess) = self.v2.sessions.get_mut(session_id) {
                        live_sess
                            .prefetched_this_wait
                            .insert(seg.segment_id.clone());
                        live_sess.active_cancel_tokens.push((
                            cancel_token,
                            sess.domain.clone(),
                            chosen_worker.clone(),
                        ));
                    }
                    let deadline_ms = self.prefetch_deadline_ms(30_000.0);
                    let token_range = seg.token_range();
                    self.v2.enqueue(V2DeliveryItem {
                        domain: sess.domain.clone(),
                        target: V2Target::ExactWorker(chosen_worker),
                        session_id: session_id.to_owned(),
                        action: Hint::PrefetchSegment,
                        pages: seg.page_hashes,
                        segment_id: Some(seg.segment_id),
                        token_range: Some(token_range),
                        tier_policy: None,
                        release: None,
                        prefetch: Some(payload),
                        cancel_token: None,
                        recompute: None,
                        is_unshared_promo: false,
                        deadline: now + Duration::from_millis(deadline_ms),
                    });
                    admitted += 1;
                }
                SegmentPrefetchDecision::FallbackRecompute { .. } => {
                    self.v2.record_prefetch_skip("lookahead_fallback_recompute");
                }
                SegmentPrefetchDecision::DeferTooEarly { .. } => {
                    self.v2.record_prefetch_skip("lookahead_defer_too_early");
                }
                SegmentPrefetchDecision::Skip { reason } => {
                    self.v2.record_prefetch_skip(reason);
                }
            }
        }
    }

    /// Hook called when an inference turn finishes (from Router HTTP completion or `tool_wait`).
    pub(super) fn on_turn_finished_v2(&mut self, done: crate::ingress::TurnCompletion) {
        if !self.config.token_orchestrator.enabled {
            return;
        }
        let now = done.finished_at;
        let Some(sess) = self.v2.sessions.get_mut(&done.session_id) else {
            return;
        };
        if !done.worker.is_empty() {
            sess.last_worker = done.worker;
        }
        sess.waiting_since = Some(now);
        sess.last_turn_finished_at = Some(now);
        if done.tool_name.is_some() {
            sess.tool_name = done.tool_name;
        }
        if done.group_id.is_some() {
            sess.group_id = done.group_id;
        }
        sess.prefetched_this_wait.clear();
        sess.active_cancel_tokens.clear();
        sess.policy_revision = sess.policy_revision.saturating_add(1);
        let identity = sess.identity.clone();
        let worker = sess.last_worker.clone();
        let domain = sess.domain.clone();
        let rev = sess.policy_revision;
        let query = EstimateQuery {
            session_id: &done.session_id,
            tool_name: sess.tool_name.as_deref(),
            group_id: sess.group_id.as_deref(),
            elapsed_ms: 0.0,
            rl_group_remaining: sess.rl_group_remaining,
            ideal_tool_wait_s: sess.ideal_tool_wait_s,
            ideal_is_final_turn: sess.ideal_is_final_turn,
        };
        let wait_est = self.v2.estimator.estimate(&query);
        let segments = self.v2.prefixes.segments_for(&identity);
        if !segments.is_empty()
            && self
                .transport
                .select_exact_worker(&domain, Hint::TierPolicy, &worker)
                .is_some()
        {
            self.emit_tier_policies_for_segments(
                &done.session_id,
                &worker,
                &domain,
                &segments,
                &wait_est,
                rev,
                now,
            );
        }
    }

    /// Periodic rolling Future planner tick: re-evaluates all waiting sessions conditioned
    /// on elapsed time `tau`, admits timely profitable `PREFETCH_SEGMENT(SharedDram)`,
    /// and emits `RECOMPUTE_ADVICE` or cancels low-priority prefetches under L3 congestion.
    pub(super) fn rolling_planner_tick(&mut self) {
        if !self.config.token_orchestrator.enabled {
            return;
        }
        let now = Instant::now();
        let tick_dur = Duration::from_millis(self.config.token_orchestrator.planner_tick_ms);
        if now.saturating_duration_since(self.v2.last_planner_tick) < tick_dur {
            return;
        }
        self.v2.last_planner_tick = now;

        // Reap expired in-flight v2 entries.
        self.v2.inflight.retain(|_, item| item.deadline > now);

        let cfg = self.config.token_orchestrator.clone();
        let pressure = self.v2.telemetry.pressure(&cfg, now);

        // If L3 became severely congested with active demand reads, cancel low-priority prefetches.
        if cfg.l3_throttle_enabled
            && pressure.active_on_demand_reads > 0
            && pressure.l3_congestion >= 0.75
        {
            let mut to_cancel = Vec::new();
            for sess in self.v2.sessions.values_mut() {
                if sess.group_id.is_none() && !sess.active_cancel_tokens.is_empty() {
                    to_cancel.extend(
                        sess.active_cancel_tokens
                            .drain(..)
                            .map(|(t, d, w)| (sess.identity.session_id.clone(), t, d, w)),
                    );
                }
            }
            for (sid, tok, dom, w_url) in to_cancel {
                if self
                    .transport
                    .select(&dom, Hint::CancelPrefetch, &w_url)
                    .is_some()
                {
                    self.v2.enqueue(V2DeliveryItem {
                        domain: dom,
                        target: V2Target::ExactWorker(w_url),
                        session_id: sid.clone(),
                        action: Hint::CancelPrefetch,
                        pages: Vec::new(),
                        segment_id: None,
                        token_range: None,
                        tier_policy: None,
                        release: None,
                        prefetch: None,
                        cancel_token: Some(tok),
                        recompute: None,
                        is_unshared_promo: false,
                        deadline: now + Duration::from_millis(self.config.rpc_timeout_ms),
                    });
                    if let Ok(mut guard) = self.shared.write() {
                        guard
                            .session_prefetch_status
                            .insert(sid, "canceled_congested".into());
                    }
                }
            }
        }

        // Snapshot waiting sessions so we can mutate `self.v2.outbox` cleanly.
        let waiting_ids: Vec<String> = self
            .v2
            .sessions
            .iter()
            .filter(|(_, s)| s.waiting_since.is_some())
            .map(|(k, _)| k.clone())
            .collect();

        for sid in waiting_ids {
            let Some(sess) = self.v2.sessions.get(&sid).cloned() else {
                continue;
            };
            let Some(waiting_since) = sess.waiting_since else {
                continue;
            };
            let elapsed_ms = now.saturating_duration_since(waiting_since).as_secs_f64() * 1000.0;
            let wait_est = self.v2.estimator.estimate(&EstimateQuery {
                session_id: &sid,
                tool_name: sess.tool_name.as_deref(),
                group_id: sess.group_id.as_deref(),
                elapsed_ms,
                rl_group_remaining: sess.rl_group_remaining,
                ideal_tool_wait_s: sess.ideal_tool_wait_s,
                ideal_is_final_turn: sess.ideal_is_final_turn,
            });
            let is_rl_high_conf =
                sess.group_id.is_some() && sess.rl_group_remaining.unwrap_or(0) > 0;
            let segments = self.v2.prefixes.segments_for(&sess.identity);
            if segments.is_empty() {
                continue;
            }
            let can_prefetch = self
                .transport
                .select(&sess.domain, Hint::PrefetchSegment, &sess.last_worker)
                .is_some();
            if !can_prefetch {
                continue;
            }

            // Evaluate segments prefix-first (high-value shared prefix before tail chunks).
            let session_total_tokens = segments.last().map_or(0, |s| s.end_token);
            let worker_t_queue_ms = self
                .v2
                .telemetry
                .worker(&sess.last_worker)
                .map(|w| w.est_queue_wait_ms(0, 0, &cfg, now))
                .unwrap_or(0.0);
            let warm_eviction_band =
                pressure.l2_utilization >= (cfg.l2_high_water - 0.06).max(cfg.l2_low_water);
            let unshared_promo_cap_bytes = if cfg.shadow_cost_gating_enabled
                && warm_eviction_band
                && pressure.cluster_dram_capacity_bytes > 0
            {
                Some(
                    (pressure.cluster_dram_capacity_bytes as f64
                        * MAX_UNSHARED_PROMO_DRAM_FRAC_PER_MIN) as u64,
                )
            } else {
                None
            };
            for seg in segments {
                if sess.prefetched_this_wait.contains(&seg.segment_id)
                    || seg.kind == SegmentKind::CompactedHistory
                {
                    continue;
                }
                let is_shared = seg.shared_refs >= 2 || is_rl_high_conf;
                if !is_shared
                    && unshared_promo_cap_bytes
                        .is_some_and(|cap| self.v2.unshared_promo_bytes_in_window(now) >= cap)
                {
                    self.v2.record_prefetch_skip("unshared_promo_churn_budget");
                    continue;
                }
                let cancel_token = format!("pf-{}-{}-{}", sid, seg.start_token, self.serial + 1);
                let decision = evaluate_prefetch_admission(
                    &seg,
                    session_total_tokens,
                    &wait_est,
                    &sess.last_worker,
                    0,
                    is_rl_high_conf,
                    cancel_token.clone(),
                    &self.v2.telemetry,
                    &cfg,
                    now,
                );
                match decision {
                    SegmentPrefetchDecision::Admit(payload) => {
                        let target_worker = self
                            .transport
                            .workers_in_domain(&sess.domain, Hint::PrefetchSegment);
                        let chosen_worker = self
                            .v2
                            .telemetry
                            .least_busy_prefetch_worker(&target_worker, now)
                            .cloned()
                            .unwrap_or_else(|| sess.last_worker.clone());
                        if let Some(live_sess) = self.v2.sessions.get_mut(&sid) {
                            live_sess
                                .prefetched_this_wait
                                .insert(seg.segment_id.clone());
                            live_sess.active_cancel_tokens.push((
                                cancel_token,
                                sess.domain.clone(),
                                chosen_worker.clone(),
                            ));
                        }
                        let deadline_ms =
                            self.prefetch_deadline_ms(wait_est.remaining_ms + worker_t_queue_ms);
                        let token_range = seg.token_range();
                        self.v2.enqueue(V2DeliveryItem {
                            domain: sess.domain.clone(),
                            target: V2Target::ExactWorker(chosen_worker),
                            session_id: sid.clone(),
                            action: Hint::PrefetchSegment,
                            pages: seg.page_hashes,
                            segment_id: Some(seg.segment_id),
                            token_range: Some(token_range),
                            tier_policy: None,
                            release: None,
                            prefetch: Some(payload),
                            cancel_token: None,
                            recompute: None,
                            is_unshared_promo: !is_shared,
                            deadline: now + Duration::from_millis(deadline_ms),
                        });
                        // Limit speculative admission to at most 1 segment per session per tick
                        // to keep local PCIe and shared SSD bursts smooth.
                        break;
                    }
                    SegmentPrefetchDecision::FallbackRecompute { .. } => {
                        // Worker-wide hysteresis-gated `maybe_emit_worker_recompute_advice`
                        // owns bounded `RECOMPUTE_ADVICE`; never flood per-segment skip hints
                        // on every 250ms tick or bypass `max_recompute_fallback_tokens`.
                        if let Ok(mut guard) = self.shared.write() {
                            guard
                                .session_prefetch_status
                                .insert(sid.clone(), "recompute_fallback".into());
                        }
                        break;
                    }
                    SegmentPrefetchDecision::DeferTooEarly { .. }
                    | SegmentPrefetchDecision::Skip { .. } => {}
                }
            }
        }
        self.gate.poke_waiters(&self.v2.telemetry);
        self.sync_shared_view();
    }

    /// Intercept explicit `/v1/kv/control` (`sglang.pin` / `sglang.prefetch`) and
    /// `prepare`/`resume` requests when `token_orchestrator.enabled == true` and the
    /// worker speaks v2 hints, routing them through Hybrid Segment Slicing, `Value(s)`
    /// tiering, L2 high-watermark churn gating, and the 3 admission inequalities instead
    /// of blind monolithic 64K legacy PIN/PREFETCH calls.
    pub(super) fn try_submit_v2(
        &mut self,
        key: &Key,
        request: &Request,
        fingerprint: &str,
        revision: u64,
    ) -> Option<Result<Value>> {
        if !self.config.token_orchestrator.enabled {
            return None;
        }
        let action = request.action?;
        let sid = &key.0.session_id;
        let sess = self.v2.sessions.get(sid)?.clone();
        let needed_hint = match action {
            Action::Pin => Hint::TierPolicy,
            Action::Prefetch => Hint::PrefetchSegment,
        };
        self.transport
            .select(&sess.domain, needed_hint, &sess.last_worker)?;

        let now = Instant::now();
        let segments = self.v2.prefixes.segments_for(&sess.identity);
        let cfg = self.config.token_orchestrator.clone();
        let elapsed_ms = sess
            .waiting_since
            .map(|w| now.saturating_duration_since(w).as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let wait_est = self.v2.estimator.estimate(&EstimateQuery {
            session_id: sid,
            tool_name: sess.tool_name.as_deref(),
            group_id: sess.group_id.as_deref(),
            elapsed_ms,
            rl_group_remaining: sess.rl_group_remaining,
            ideal_tool_wait_s: sess.ideal_tool_wait_s,
            ideal_is_final_turn: sess.ideal_is_final_turn,
        });

        let mut submitted_segments = 0u64;
        let mut skipped_reason: Option<&'static str> = None;
        match action {
            Action::Pin => {
                if request.mode == Some(PinMode::Release) {
                    if self
                        .transport
                        .select_exact_worker(&sess.domain, Hint::ReleaseSegment, &sess.last_worker)
                        .is_some()
                    {
                        self.v2.enqueue(V2DeliveryItem {
                            domain: sess.domain.clone(),
                            target: V2Target::ExactWorker(sess.last_worker.clone()),
                            session_id: sid.clone(),
                            action: Hint::ReleaseSegment,
                            pages: Vec::new(),
                            segment_id: None,
                            token_range: None,
                            tier_policy: None,
                            release: Some(ReleasePayload {
                                reason: ReleaseReason::Finished,
                                cancel_inflight_prefetch: true,
                                evict_from_store: false,
                            }),
                            prefetch: None,
                            cancel_token: None,
                            recompute: None,
                            is_unshared_promo: false,
                            deadline: now + Duration::from_millis(self.config.rpc_timeout_ms),
                        });
                    }
                } else {
                    if let Some(live) = self.v2.sessions.get_mut(sid) {
                        live.waiting_since.get_or_insert(now);
                        live.last_turn_finished_at.get_or_insert(now);
                        live.policy_revision = live.policy_revision.saturating_add(1);
                    }
                    let rev = self.v2.sessions.get(sid).map_or(1, |s| s.policy_revision);
                    self.emit_tier_policies_for_segments(
                        sid,
                        &sess.last_worker,
                        &sess.domain,
                        &segments,
                        &wait_est,
                        rev,
                        now,
                    );
                    submitted_segments = segments.len() as u64;
                }
            }
            Action::Prefetch => {
                let is_rl_high_conf =
                    sess.group_id.is_some() && sess.rl_group_remaining.unwrap_or(0) > 0;
                let session_total_tokens = segments.last().map_or(0, |s| s.end_token);
                let worker_t_queue_ms = self
                    .v2
                    .telemetry
                    .worker(&sess.last_worker)
                    .map(|w| w.est_queue_wait_ms(0, 0, &cfg, now))
                    .unwrap_or(0.0);
                for seg in segments {
                    if seg.kind == SegmentKind::CompactedHistory {
                        continue;
                    }
                    let cancel_token =
                        format!("pf-{}-{}-{}", sid, seg.start_token, self.serial + 1);
                    match evaluate_prefetch_admission(
                        &seg,
                        session_total_tokens,
                        &wait_est,
                        &sess.last_worker,
                        0,
                        is_rl_high_conf,
                        cancel_token.clone(),
                        &self.v2.telemetry,
                        &cfg,
                        now,
                    ) {
                        SegmentPrefetchDecision::Admit(payload) => {
                            let workers = self
                                .transport
                                .workers_in_domain(&sess.domain, Hint::PrefetchSegment);
                            let chosen = self
                                .v2
                                .telemetry
                                .least_busy_prefetch_worker(&workers, now)
                                .cloned()
                                .unwrap_or_else(|| sess.last_worker.clone());
                            if let Some(live) = self.v2.sessions.get_mut(sid) {
                                live.prefetched_this_wait.insert(seg.segment_id.clone());
                                live.active_cancel_tokens.push((
                                    cancel_token,
                                    sess.domain.clone(),
                                    chosen.clone(),
                                ));
                            }
                            let deadline_ms = self
                                .prefetch_deadline_ms(wait_est.remaining_ms + worker_t_queue_ms);
                            let token_range = seg.token_range();
                            self.v2.enqueue(V2DeliveryItem {
                                domain: sess.domain.clone(),
                                target: V2Target::ExactWorker(chosen),
                                session_id: sid.clone(),
                                action: Hint::PrefetchSegment,
                                pages: seg.page_hashes,
                                segment_id: Some(seg.segment_id),
                                token_range: Some(token_range),
                                tier_policy: None,
                                release: None,
                                prefetch: Some(payload),
                                cancel_token: None,
                                recompute: None,
                                is_unshared_promo: false,
                                deadline: now + Duration::from_millis(deadline_ms),
                            });
                            submitted_segments += 1;
                        }
                        SegmentPrefetchDecision::FallbackRecompute { .. } => {
                            skipped_reason = Some("recompute_fallback");
                        }
                        SegmentPrefetchDecision::DeferTooEarly { .. } => {
                            skipped_reason = Some("deferred_too_early");
                        }
                        SegmentPrefetchDecision::Skip { reason } => {
                            skipped_reason = Some(reason);
                        }
                    }
                }
            }
        }

        // Return a clean settled Intent so callers (e.g. agentx_lifecycle.py) receive HTTP 200
        // and clean `quiescent: true` receipts without blind monolithic legacy ops.
        let mut job = Job::queued(
            sess.last_worker,
            sess.domain,
            needed_hint,
            Duration::from_millis(self.config.operation_ttl_ms),
        );
        job.update.status = if submitted_segments > 0 || action == Action::Pin {
            Status::Completed
        } else {
            Status::Deferred
        };
        job.update.submitted = submitted_segments;
        job.update.code = skipped_reason.map(str::to_owned);
        self.serial += 1;
        let intent = Intent {
            sequence: self.serial,
            fingerprint: fingerprint.to_owned(),
            snapshot_revision: revision,
            scopes: vec![],
            jobs: vec![job],
            gaps: vec![],
            expires: Some(now + self.ttl()),
            automatic: false,
        };
        let limit = self
            .config
            .max_operations
            .min(self.config.limits.max_intents);
        if self.operations.len() >= limit {
            self.operations.retain(|_, op| !op.settled());
        }
        let view = intent.view(&key.1);
        if self.operations.len() < limit {
            self.operations.insert(key.clone(), intent);
        }
        self.last_seen.insert(key.0.clone(), now);
        Some(Ok(view))
    }

    /// Handle explicit context compaction event: release superseded `CompactedHistory` segments.
    pub(super) fn on_compaction_v2(&mut self, task: &SessionIdentity, watermark_tokens: u64) {
        if !self.config.token_orchestrator.enabled {
            return;
        }
        let now = Instant::now();
        let Some(sess) = self.v2.sessions.get_mut(&task.session_id) else {
            return;
        };
        sess.compaction_watermark_tokens = Some(watermark_tokens);
        let worker = sess.last_worker.clone();
        let domain = sess.domain.clone();
        let segs = self.v2.prefixes.segments_for(task);
        if self
            .transport
            .select_exact_worker(&domain, Hint::ReleaseSegment, &worker)
            .is_none()
        {
            return;
        }
        for seg in segs {
            if seg.end_token <= watermark_tokens && seg.shared_refs <= 1 {
                let exclusive_pages: Vec<String> = seg
                    .page_hashes
                    .into_iter()
                    .filter(|h| self.v2.prefixes.page_ref_count(h) <= 1)
                    .collect();
                if exclusive_pages.is_empty() {
                    continue;
                }
                self.v2.active_soft_pins.remove(&seg.segment_id);
                let token_range = [seg.start_token, seg.end_token];
                self.v2.enqueue(V2DeliveryItem {
                    domain: domain.clone(),
                    target: V2Target::ExactWorker(worker.clone()),
                    session_id: task.session_id.clone(),
                    action: Hint::ReleaseSegment,
                    pages: exclusive_pages,
                    segment_id: Some(seg.segment_id),
                    token_range: Some(token_range),
                    tier_policy: None,
                    release: Some(ReleasePayload {
                        reason: ReleaseReason::Compacted,
                        cancel_inflight_prefetch: true,
                        evict_from_store: true,
                    }),
                    prefetch: None,
                    cancel_token: None,
                    recompute: None,
                    is_unshared_promo: false,
                    deadline: now + Duration::from_millis(self.config.rpc_timeout_ms),
                });
            }
        }
    }

    /// Handle finished / early-stopped / cancelled sessions: immediately release unreferenced
    /// exclusive segments and cancel pending prefetches.
    pub(super) fn on_sessions_ended_v2(&mut self, ended: &[SessionIdentity], early_stop: bool) {
        if !self.config.token_orchestrator.enabled {
            return;
        }
        let now = Instant::now();
        let reason = if early_stop {
            ReleaseReason::EarlyStop
        } else {
            ReleaseReason::Finished
        };
        for task in ended {
            self.gate.on_session_finished(&task.session_id);
            let unreferenced = self.v2.prefixes.remove_session(task);
            let removed = self.v2.sessions.remove(&task.session_id);
            if let Some(sess) = &removed {
                self.v2.estimator.observe_terminal(
                    &task.session_id,
                    sess.tool_name.as_deref(),
                    sess.group_id.as_deref(),
                );
                for (tok, dom, w_url) in &sess.active_cancel_tokens {
                    if self
                        .transport
                        .select(dom, Hint::CancelPrefetch, w_url)
                        .is_some()
                    {
                        self.v2.enqueue(V2DeliveryItem {
                            domain: dom.clone(),
                            target: V2Target::ExactWorker(w_url.clone()),
                            session_id: task.session_id.clone(),
                            action: Hint::CancelPrefetch,
                            pages: Vec::new(),
                            segment_id: None,
                            token_range: None,
                            tier_policy: None,
                            release: None,
                            prefetch: None,
                            cancel_token: Some(tok.clone()),
                            recompute: None,
                            is_unshared_promo: false,
                            deadline: now + Duration::from_millis(self.config.rpc_timeout_ms),
                        });
                    }
                }
                if self
                    .transport
                    .select(&sess.domain, Hint::ReleaseSegment, &sess.last_worker)
                    .is_some()
                {
                    if unreferenced.is_empty() {
                        self.v2.enqueue(V2DeliveryItem {
                            domain: sess.domain.clone(),
                            target: V2Target::AllInDomain,
                            session_id: task.session_id.clone(),
                            action: Hint::ReleaseSegment,
                            pages: Vec::new(),
                            segment_id: None,
                            token_range: None,
                            tier_policy: None,
                            release: Some(ReleasePayload {
                                reason,
                                cancel_inflight_prefetch: true,
                                evict_from_store: false,
                            }),
                            prefetch: None,
                            cancel_token: None,
                            recompute: None,
                            is_unshared_promo: false,
                            deadline: now + Duration::from_millis(self.config.rpc_timeout_ms),
                        });
                    } else {
                        let other_workers: Vec<String> = self
                            .transport
                            .workers_in_domain(&sess.domain, Hint::ReleaseSegment)
                            .into_iter()
                            .filter(|w| w != &sess.last_worker)
                            .collect();
                        for seg in unreferenced {
                            self.v2.active_soft_pins.remove(&seg.segment_id);
                            let token_range = seg.token_range();
                            // Immediately reclaim dead unreferenced segments from shared Mooncake
                            // DRAM on a single owner peer (avoiding duplicate Master RPCs across
                            // sibling workers sharing the same Mooncake pool).
                            self.v2.enqueue(V2DeliveryItem {
                                domain: sess.domain.clone(),
                                target: V2Target::ExactWorker(sess.last_worker.clone()),
                                session_id: task.session_id.clone(),
                                action: Hint::ReleaseSegment,
                                pages: seg.page_hashes.clone(),
                                segment_id: Some(seg.segment_id.clone()),
                                token_range: Some(token_range),
                                tier_policy: None,
                                release: Some(ReleasePayload {
                                    reason,
                                    cancel_inflight_prefetch: true,
                                    evict_from_store: true,
                                }),
                                prefetch: None,
                                cancel_token: None,
                                recompute: None,
                                is_unshared_promo: false,
                                deadline: now + Duration::from_millis(self.config.rpc_timeout_ms),
                            });
                            for sibling in &other_workers {
                                self.v2.enqueue(V2DeliveryItem {
                                    domain: sess.domain.clone(),
                                    target: V2Target::ExactWorker(sibling.clone()),
                                    session_id: task.session_id.clone(),
                                    action: Hint::ReleaseSegment,
                                    pages: seg.page_hashes.clone(),
                                    segment_id: Some(seg.segment_id.clone()),
                                    token_range: Some(token_range),
                                    tier_policy: None,
                                    release: Some(ReleasePayload {
                                        reason,
                                        cancel_inflight_prefetch: true,
                                        evict_from_store: false,
                                    }),
                                    prefetch: None,
                                    cancel_token: None,
                                    recompute: None,
                                    is_unshared_promo: false,
                                    deadline: now
                                        + Duration::from_millis(self.config.rpc_timeout_ms),
                                });
                            }
                        }
                    }
                }
            }
            if let Ok(mut guard) = self.shared.write() {
                guard.session_last_worker.remove(&task.session_id);
                guard.warm_dram_keys.remove(&task.session_id);
                guard.session_prefetch_status.remove(&task.session_id);
            }
        }
        self.sync_shared_view();
    }

    /// Fan out pool-wide `TIER_POLICY(scope="pool", mode="suppress_l3_write")` to every
    /// registered worker before RL `weight_update`.
    pub(super) fn trigger_suppress_l3_write(&mut self, ttl_ms: u64, reason: &str, now: Instant) {
        let clamped_ttl = ttl_ms.clamp(
            self.config.token_orchestrator.min_pin_ttl_ms,
            self.config.token_orchestrator.max_pin_ttl_ms,
        );
        self.v2.telemetry.suppress_l3_until = Some(now + Duration::from_millis(clamped_ttl));
        self.v2.metrics.rl_suppress_l3_events += 1;
        let peers = self.transport.select_all_for_action(Hint::TierPolicy);
        let mut seen_domains = BTreeSet::new();
        for (_, domain, _) in peers {
            if !seen_domains.insert(domain.clone()) {
                continue;
            }
            self.v2.enqueue(V2DeliveryItem {
                domain,
                target: V2Target::AllInDomain,
                session_id: String::new(),
                action: Hint::TierPolicy,
                pages: Vec::new(),
                segment_id: None,
                token_range: None,
                tier_policy: Some(TierPolicyPayload {
                    scope: TierScope::Pool,
                    mode: TierMode::SuppressL3Write,
                    priority_score: 0.0,
                    ttl_ms: clamped_ttl,
                    revision: self.serial + 1,
                    reason: Some(reason.to_owned()),
                }),
                release: None,
                prefetch: None,
                cancel_token: None,
                recompute: None,
                is_unshared_promo: false,
                deadline: now + Duration::from_millis(self.config.rpc_timeout_ms),
            });
        }
        self.sync_shared_view();
    }

    /// Handle RL step boundary `weight_update`: invalidate all cached prefix state,
    /// cancel pending prefetches, and release pool policies cleanly.
    pub(super) fn handle_weight_update_v2(&mut self, invalidate_all: bool) -> Value {
        let now = Instant::now();
        self.v2.metrics.rl_weight_updates += 1;
        self.gate.on_weight_update();
        let ended_sessions: Vec<SessionIdentity> = if invalidate_all {
            self.index.all_sessions()
        } else {
            Vec::new()
        };
        if invalidate_all {
            for task in &ended_sessions {
                let _ = self.index.finish(task, MAX_INTEGER, false);
            }
            self.end_sessions(&ended_sessions);
            self.v2.prefixes.clear();
            self.v2.sessions.clear();
            self.v2.estimator.reset_groups();
            self.v2.telemetry.invalidate_all_cache_state();
            self.v2.last_recompute_decision.clear();
            self.v2.active_soft_pins.clear();
            self.v2.recent_unshared_promotions.clear();
            self.v2.outbox.clear();
            if let Ok(mut guard) = self.shared.write() {
                guard.session_last_worker.clear();
                guard.group_workers.clear();
                guard.warm_dram_keys.clear();
                guard.session_prefetch_status.clear();
            }
        } else {
            self.v2.telemetry.suppress_l3_until = None;
            self.v2.estimator.reset_groups();
        }
        // Reset pool-wide suppress_l3_write on all registered Linkers for the next RL step.
        let peers = self.transport.select_all_for_action(Hint::TierPolicy);
        let mut seen_domains = BTreeSet::new();
        for (_, domain, _) in peers {
            if !seen_domains.insert(domain.clone()) {
                continue;
            }
            self.v2.enqueue(V2DeliveryItem {
                domain,
                target: V2Target::AllInDomain,
                session_id: String::new(),
                action: Hint::TierPolicy,
                pages: Vec::new(),
                segment_id: None,
                token_range: None,
                tier_policy: Some(TierPolicyPayload {
                    scope: TierScope::Pool,
                    mode: TierMode::Normal,
                    priority_score: 0.0,
                    ttl_ms: self.config.token_orchestrator.min_pin_ttl_ms,
                    revision: self.serial + 1,
                    reason: Some("weight_update_reset".into()),
                }),
                release: None,
                prefetch: None,
                cancel_token: None,
                recompute: None,
                is_unshared_promo: false,
                deadline: now + Duration::from_millis(self.config.rpc_timeout_ms),
            });
        }
        self.sync_shared_view();
        json!({
            "state": "weight_update_applied",
            "invalidated_sessions": ended_sessions.len(),
        })
    }

    /// Dispatch queued TokenOrchestrator v2 ZMQ hints with per-worker concurrency & byte caps.
    pub(super) async fn dispatch_v2(&mut self) {
        if self.v2.outbox.is_empty() {
            return;
        }
        let now = Instant::now();
        let max_prefetch_inflight = self
            .config
            .token_orchestrator
            .per_worker_prefetch_concurrency
            .saturating_mul(self.config.max_workers.max(1));
        let mut inflight_prefetches = self
            .v2
            .inflight
            .values()
            .filter(|i| i.action == Hint::PrefetchSegment && i.deadline > now)
            .count();

        let mut deferred_back = VecDeque::new();
        while let Some(item) = self.v2.outbox.pop_front() {
            if item.deadline <= now {
                continue;
            }
            if item.action == Hint::PrefetchSegment && inflight_prefetches >= max_prefetch_inflight
            {
                deferred_back.push_back(item);
                continue;
            }

            let target_peers: Vec<Bytes> = match &item.target {
                V2Target::ExactWorker(worker) => self
                    .transport
                    .select_exact_worker(&item.domain, item.action, worker)
                    .into_iter()
                    .collect(),
                V2Target::AllInDomain => self
                    .transport
                    .select_all_in_domain(&item.domain, item.action)
                    .into_iter()
                    .map(|(peer, _)| peer)
                    .collect(),
            };

            for peer in target_peers {
                let id = self.next_id();
                let remaining = item.deadline.saturating_duration_since(now);
                let max_deadline_ms = if item.action == Hint::PrefetchSegment {
                    self.config.operation_ttl_ms.clamp(10_000, 45_000)
                } else {
                    self.config.rpc_timeout_ms
                };
                let delivery = Delivery {
                    id: &id,
                    domain: &item.domain,
                    session_id: &item.session_id,
                    action: item.action,
                    deadline_ms: now_ms()
                        + remaining.as_millis().min(max_deadline_ms as u128) as u64,
                    max_objects: self.config.max_prefetch_objects,
                    pages: &item.pages,
                    deadlines: BTreeMap::new(),
                    segment_id: item.segment_id.as_deref(),
                    token_range: item.token_range,
                    tier_policy: item.tier_policy.as_ref(),
                    release: item.release.as_ref(),
                    prefetch: item.prefetch.as_ref(),
                    cancel_token: item.cancel_token.as_deref(),
                    recompute: item.recompute.as_ref(),
                };
                let send_res = tokio::time::timeout(
                    remaining.min(Duration::from_millis(self.config.poll_ms)),
                    self.transport.send(peer, &delivery),
                )
                .await;
                if matches!(send_res, Ok(Ok(()))) {
                    match item.action {
                        Hint::TierPolicy => self.v2.metrics.tier_policy_sent += 1,
                        Hint::ReleaseSegment => self.v2.metrics.release_segment_sent += 1,
                        Hint::PrefetchSegment => {
                            self.v2.metrics.prefetch_segment_sent += 1;
                            inflight_prefetches += 1;
                        }
                        Hint::CancelPrefetch => self.v2.metrics.cancel_prefetch_sent += 1,
                        Hint::RecomputeAdvice => self.v2.metrics.recompute_advice_sent += 1,
                        _ => {}
                    }
                    let bytes = item
                        .token_range
                        .map(|[a, b]| {
                            b.saturating_sub(a)
                                .saturating_mul(self.config.token_orchestrator.bytes_per_token)
                        })
                        .unwrap_or(0);
                    self.v2.inflight.insert(
                        id,
                        InflightV2 {
                            action: item.action,
                            session_id: item.session_id.clone(),
                            segment_id: item.segment_id.clone(),
                            cancel_token: item
                                .prefetch
                                .as_ref()
                                .map(|p| p.cancel_token.clone())
                                .or_else(|| item.cancel_token.clone()),
                            bytes,
                            is_unshared_promo: item.is_unshared_promo,
                            sent_at: now,
                            deadline: item.deadline,
                        },
                    );
                }
            }
        }
        self.v2.outbox.extend(deferred_back);
    }

    /// Process a ZMQ receipt for an automated v2 hint, returning true if handled.
    pub(super) fn complete_v2(&mut self, peer: &Bytes, id: &str, update: &Update) -> bool {
        let Some(entry) = self.v2.inflight.remove(id) else {
            return false;
        };
        let now = Instant::now();
        if let Some(tele) = &update.telemetry {
            if let Some((worker_url, pool)) = self.transport.peer_worker_and_pool(peer) {
                self.handle_telemetry(worker_url, pool, tele.clone(), None);
            }
        }
        if entry.action == Hint::PrefetchSegment {
            // Charge the rolling unshared-promotion churn budget strictly for ACTUAL SSD->DRAM
            // bytes promoted (not 0-byte already-in-DRAM receipts!).
            if entry.is_unshared_promo && update.submitted_bytes > 0 {
                self.v2.record_unshared_promo(now, update.submitted_bytes);
            }
            let status_label = match update.status {
                Status::Completed | Status::Submitted | Status::Partial => {
                    if let Ok(mut guard) = self.shared.write() {
                        guard.warm_dram_keys.insert(entry.session_id.clone(), now);
                        if let Some(sess) = self.v2.sessions.get(&entry.session_id) {
                            if let Some(gid) = &sess.group_id {
                                guard.warm_dram_keys.insert(gid.clone(), now);
                            }
                        }
                    }
                    "ready"
                }
                Status::Cancelled => "canceled",
                Status::Expired => "expired",
                Status::Deferred | Status::Skipped => "deferred_congested",
                _ => "failed",
            };
            if let Some(sess) = self.v2.sessions.get_mut(&entry.session_id) {
                if let Some(tok) = &entry.cancel_token {
                    sess.active_cancel_tokens.retain(|(t, _, _)| t != tok);
                }
            }
            if let Ok(mut guard) = self.shared.write() {
                guard
                    .session_prefetch_status
                    .insert(entry.session_id, status_label.into());
            }
            let _ = (entry.segment_id, entry.bytes, entry.sent_at);
        }
        true
    }
}
