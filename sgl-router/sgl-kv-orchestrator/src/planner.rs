// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Past / Present / Future unified KV cache planner:
//!
//! - **Past**: per-segment `Value(s)` scoring, elastic L2 utilization, strictly bounded TTL
//!   (no permanent priority), immediate release on compaction/finish/early-stop, and RL
//!   end-of-step `suppress_l3_write`.
//! - **Present**: 3 admission inequalities (`T_use = T_tool_rem + T_queue`,
//!   `T_io_queue + T_xfer <= T_use <= T_stay`, `T_io_queue + T_xfer < T_recompute`,
//!   `p * dT_saved > C_evict + C_local_bw + C_shared_io`), global L3 contention throttling,
//!   contiguous-prefix `RECOMPUTE_ADVICE`, and Joint Routing + Delayed GPU Binding.
//! - **Future**: rolling `tau`-conditioned prefetch timing and cancellation on load flips.

use crate::{
    config::TokenOrchestratorConfig,
    estimator::WaitEstimate,
    protocol::{
        PrefetchPayload, PrefetchPriorityClass, PrefetchTargetScope, RecomputeAdvicePayload,
        RecomputeDecision, RecomputeScope, TierMode, TierPolicyPayload, TierScope,
    },
    segment::{Segment, SegmentKind},
    telemetry::ClusterTelemetry,
};
use std::time::Instant;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Outcome of evaluating the 3 admission inequalities for one segment.
#[derive(Clone, Debug, PartialEq)]
pub enum SegmentPrefetchDecision {
    /// Admit SSD->DRAM prefetch now with the given payload.
    Admit(PrefetchPayload),
    /// Still too early (`T_use` exceeds lead window); re-evaluate on a future rolling tick.
    DeferTooEarly { wait_ms: f64 },
    /// Loading from congested L3 SSD is slower than GPU prefill recompute.
    FallbackRecompute { recompute_ms: f64, load_ms: f64 },
    /// Rejected by timing (`T_use < load` or `T_use > T_stay`), low confidence, or shadow cost.
    Skip { reason: &'static str },
}

/// Candidate worker metadata passed into joint routing (`min_w(T_queue(w) + T_load(s,w))`).
#[derive(Clone, Debug)]
pub struct RoutingCandidate<'a> {
    pub worker_url: &'a str,
    pub router_inflight: usize,
    /// Sum of in-flight prompt tokens currently routed to this worker (Router-local live view).
    pub router_inflight_tokens: usize,
    /// Whether this candidate is the session's previous worker.
    pub is_previous_worker: bool,
    /// Whether this candidate already hosts active sibling trajectories of the same RL group.
    pub hosts_same_group: bool,
}

/// Result of joint routing evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct JointRoutingDecision {
    pub selected_worker: String,
    pub switched_from_baseline: bool,
    pub selected_cost_ms: f64,
    pub baseline_cost_ms: f64,
}

/// Compute GPU prefill recompute duration `T_recompute(s)` in milliseconds.
pub fn recompute_ms(
    tokens: u64,
    worker_url: &str,
    telemetry: &ClusterTelemetry,
    config: &TokenOrchestratorConfig,
    now: Instant,
) -> f64 {
    let rate = telemetry
        .worker(worker_url)
        .map(|w| w.effective_prefill_tok_per_sec(config, now))
        .unwrap_or(config.default_prefill_tok_per_sec)
        .max(100.0);
    (tokens as f64 / rate) * 1000.0
}

/// Compute SSD transfer duration `T_xfer_ssd(s)` in milliseconds.
pub fn ssd_xfer_ms(
    bytes: u64,
    worker_url: &str,
    telemetry: &ClusterTelemetry,
    config: &TokenOrchestratorConfig,
    now: Instant,
) -> f64 {
    let bw = telemetry
        .worker(worker_url)
        .map(|w| w.effective_ssd_bw_bps(config, now))
        .unwrap_or(config.default_ssd_bw_bps)
        .max(1e6);
    (bytes as f64 / bw) * 1000.0
}

/// Compute L2 DRAM -> GPU transfer duration `T_xfer_dram(s, w)` in milliseconds.
pub fn dram_xfer_ms(
    bytes: u64,
    worker_url: &str,
    telemetry: &ClusterTelemetry,
    config: &TokenOrchestratorConfig,
    now: Instant,
) -> f64 {
    let bw = telemetry
        .worker(worker_url)
        .map(|w| w.effective_local_bw_bps(config, now))
        .unwrap_or(config.default_dram_bw_bps)
        .max(1e6);
    (bytes as f64 / bw) * 1000.0
}

/// Past: compute model-agnostic dimensionless reuse value `Value(s)` from `docs/1222 idea.md` §4.1,
/// normalized by the model's baseline unit recompute density (`s / GiB`) and a 60s reference horizon
/// so elastic L2 thresholds behave consistently across Qwen3-32B (`256 KiB/tok`), Qwen3-30B-A3B
/// (`98 KiB/tok`), and Qwen3-8B (`147 KiB/tok`).
pub fn segment_value_score(
    seg: &Segment,
    t_reuse_ms: f64,
    worker_url: &str,
    telemetry: &ClusterTelemetry,
    config: &TokenOrchestratorConfig,
    now: Instant,
) -> f64 {
    let t_recomp_s = recompute_ms(seg.token_len(), worker_url, telemetry, config, now) / 1000.0;
    let bytes_gib = (seg.bytes as f64 / GIB).max(1e-4);
    let base_bytes_per_tok_gib = (config.bytes_per_token as f64 / GIB).max(1e-9);
    let base_density_s_per_gib =
        (1.0 / config.default_prefill_tok_per_sec.max(100.0)) / base_bytes_per_tok_gib;
    let rel_density =
        ((t_recomp_s / bytes_gib) / base_density_s_per_gib.max(1e-6)).clamp(0.25, 4.0);
    let reuse_s = (t_reuse_ms / 1000.0).max(0.5);
    let refs = seg.shared_refs.max(1) as f64;
    let kind_weight = match seg.kind {
        SegmentKind::SharedSystem => 1.5,
        SegmentKind::SharedAncestor => 1.25,
        SegmentKind::HistoryChunk => 1.0,
        SegmentKind::ExclusiveTail => 0.75,
        SegmentKind::CompactedHistory => 0.0,
    };
    kind_weight * refs * rel_density * (60.0 / reuse_s)
}

/// Past: choose elastic L2/L3 `TierPolicyPayload` for a segment with strictly bounded TTL.
#[allow(clippy::too_many_arguments)]
pub fn decide_tier_policy(
    seg: &Segment,
    session_total_tokens: u64,
    wait: &WaitEstimate,
    worker_url: &str,
    revision: u64,
    telemetry: &ClusterTelemetry,
    config: &TokenOrchestratorConfig,
    now: Instant,
) -> TierPolicyPayload {
    // End-of-step RL Rollout: suppress L3 writes when remaining work fits in L1/L2 before weight_update.
    if telemetry.suppress_l3_until.is_some_and(|until| until > now) {
        let remaining_ttl = telemetry
            .suppress_l3_until
            .map(|u| u.saturating_duration_since(now).as_millis() as u64)
            .unwrap_or(config.min_pin_ttl_ms)
            .clamp(config.min_pin_ttl_ms, config.max_pin_ttl_ms);
        return TierPolicyPayload {
            scope: TierScope::Segment,
            mode: TierMode::SuppressL3Write,
            priority_score: 0.0,
            ttl_ms: remaining_ttl,
            revision,
            reason: Some("rl_weight_update_near".into()),
        };
    }

    if !wait.will_return || seg.kind == SegmentKind::CompactedHistory {
        return TierPolicyPayload {
            scope: TierScope::Segment,
            mode: TierMode::DeprioritizeL2,
            priority_score: 0.0,
            ttl_ms: config.min_pin_ttl_ms,
            revision,
            reason: Some("dead_or_terminal".into()),
        };
    }

    // Optional FlatCake/BraidKV-style static whole-request length-based placement for ablations:
    // short requests (`<= static_limit`) stay in DRAM; long requests (`> static_limit`) bypass L2 to SSD.
    if let Some(static_limit) = config.static_dram_max_tokens {
        let mode = if session_total_tokens <= static_limit {
            TierMode::PreferDram
        } else {
            TierMode::DeprioritizeL2
        };
        return TierPolicyPayload {
            scope: TierScope::Segment,
            mode,
            priority_score: if mode == TierMode::PreferDram {
                0.8
            } else {
                0.1
            },
            ttl_ms: config.max_pin_ttl_ms,
            revision,
            reason: Some("static_length_tier_split".into()),
        };
    }

    let pressure = telemetry.pressure(config, now);
    let t_queue_ms = telemetry
        .worker(worker_url)
        .map(|w| w.est_queue_wait_ms(0, 0, config, now))
        .unwrap_or(0.0);
    let t_use_ms = wait.remaining_ms + t_queue_ms;
    let value = segment_value_score(seg, t_use_ms, worker_url, telemetry, config, now);

    // Dimensionless elastic threshold: low when L2 DRAM has plenty of room, rises under pressure.
    let dynamic_threshold = if pressure.l2_utilization < config.l2_low_water {
        0.25
    } else if pressure.l2_utilization < config.l2_high_water {
        0.55
    } else {
        1.50
    };

    // Bounded TTL strictly clamped to `[min_pin_ttl_ms, max_pin_ttl_ms]` (never permanent!).
    // On cold-start (`PriorFallback`), floor history-chunk TTL so first-write soft-pins don't
    // expire in 3-7s before multi-turn reuse arrives.
    let is_prior_fallback = wait.source == crate::estimator::EstimateSource::PriorFallback;
    let effective_ttl_horizon_ms = if is_prior_fallback {
        t_use_ms.max(45_000.0)
    } else {
        t_use_ms
    };
    let bounded_ttl = ((effective_ttl_horizon_ms * 1.25).round() as u64)
        .clamp(config.min_pin_ttl_ms, config.max_pin_ttl_ms);
    let score = (value / (value + 1.0)) as f32;

    // Deprioritize cold exclusive tails once DRAM enters the warm operating band
    // (preserving soft-pin space for genuinely shared multi-session prefix segments).
    let l2_warm_water = if config.l2_high_water > 0.0 {
        (0.5 * (config.l2_low_water + config.l2_high_water)).min(config.l2_high_water)
    } else {
        0.0
    };
    let is_proven_shared = seg.shared_refs >= 2;
    if is_proven_shared
        && matches!(
            seg.kind,
            SegmentKind::SharedSystem | SegmentKind::SharedAncestor | SegmentKind::HistoryChunk
        )
    {
        // Mooncake 0.3.14 applies soft_pin TTL at write time: grant genuinely shared prefixes
        // (`shared_refs >= 2`, e.g., RL groups / shared system prompts / forked branches) the
        // full bounded `max_pin_ttl_ms` on write (still immediately released via RELEASE_SEGMENT).
        TierPolicyPayload {
            scope: TierScope::Segment,
            mode: TierMode::PreferDram,
            priority_score: score,
            ttl_ms: config.max_pin_ttl_ms,
            revision,
            reason: Some("shared_high_value".into()),
        }
    } else if seg.kind == SegmentKind::ExclusiveTail
        && !is_proven_shared
        && (pressure.l2_utilization >= l2_warm_water || t_use_ms > config.max_pin_ttl_ms as f64)
    {
        TierPolicyPayload {
            scope: TierScope::Segment,
            mode: TierMode::DeprioritizeL2,
            priority_score: score,
            ttl_ms: config.min_pin_ttl_ms,
            revision,
            reason: Some("cold_exclusive_tail".into()),
        }
    } else if pressure.l2_utilization < config.l2_low_water
        && value >= dynamic_threshold
        && (wait.confidence >= config.min_prefetch_confidence
            || (is_prior_fallback && seg.kind == SegmentKind::HistoryChunk))
    {
        // Only soft-pin single-session segments (`shared_refs == 1`) while L2 DRAM still has
        // abundant headroom (`< l2_low_water`); once DRAM is warm, reserving SoftPin strictly
        // for `shared_refs >= 2` avoids shrinking the active unpinned FIFO pool.
        TierPolicyPayload {
            scope: TierScope::Segment,
            mode: TierMode::PreferDram,
            priority_score: score,
            ttl_ms: bounded_ttl,
            revision,
            reason: Some("elastic_l2_high_value".into()),
        }
    } else {
        TierPolicyPayload {
            scope: TierScope::Segment,
            mode: TierMode::Normal,
            priority_score: score,
            ttl_ms: bounded_ttl,
            revision,
            reason: None,
        }
    }
}

/// Present + Future: evaluate the 3 basic admission inequalities for SSD->DRAM prefetching
/// of segment `seg` on target worker `worker_url` (or shared Mooncake DRAM pool).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_prefetch_admission(
    seg: &Segment,
    session_total_tokens: u64,
    wait: &WaitEstimate,
    worker_url: &str,
    router_inflight: usize,
    is_rl_high_confidence: bool,
    cancel_token: String,
    telemetry: &ClusterTelemetry,
    config: &TokenOrchestratorConfig,
    now: Instant,
) -> SegmentPrefetchDecision {
    if !config.dynamic_prefetch_enabled {
        return SegmentPrefetchDecision::Skip {
            reason: "dynamic_prefetch_disabled",
        };
    }
    if !wait.will_return || seg.kind == SegmentKind::CompactedHistory {
        return SegmentPrefetchDecision::Skip {
            reason: "session_not_returning",
        };
    }

    let pressure = telemetry.pressure(config, now);
    let worker_snap = telemetry.worker(worker_url).filter(|w| w.is_fresh(now));
    let t_queue_ms = telemetry
        .worker(worker_url)
        .map(|w| w.est_queue_wait_ms(router_inflight, 0, config, now))
        .unwrap_or(0.0);
    let t_use_ms = wait.remaining_ms + t_queue_ms;
    let t_stay_ms = telemetry.pool_dram_stay_ms(worker_url, config, now);

    let t_io_q_ms = pressure.global_io_queue_ms;
    let t_xfer_ssd_ms = ssd_xfer_ms(seg.bytes, worker_url, telemetry, config, now);
    let t_xfer_dram_ms = dram_xfer_ms(seg.bytes, worker_url, telemetry, config, now);
    let t_load_ssd_ms = t_io_q_ms + t_xfer_ssd_ms;

    // Because KV prefix caching is strictly contiguous, skipping `seg` forces recomputing
    // the entire suffix from `seg.start_token` to `session_total_tokens` on the GPU.
    // When requests are already queued on GPU compute, synchronous recompute delays both this
    // request and queued followers (whereas async SharedDram prefetch uses zero GPU compute).
    let recompute_cascade_tokens = session_total_tokens
        .saturating_sub(seg.start_token)
        .max(seg.token_len());
    let waiting_reqs = worker_snap.map(|w| w.telemetry.waiting_reqs).unwrap_or(0);
    let gpu_contention_factor = 1.0 + 0.50 * (waiting_reqs.min(10) as f64);
    let t_recomp_ms = recompute_ms(recompute_cascade_tokens, worker_url, telemetry, config, now)
        * gpu_contention_factor;

    // Inequality 2 (Path): SSD load must beat GPU prefill recompute of the dependent suffix.
    if config.recompute_fallback_enabled && t_load_ssd_ms >= t_recomp_ms {
        return SegmentPrefetchDecision::FallbackRecompute {
            recompute_ms: t_recomp_ms,
            load_ms: t_load_ssd_ms,
        };
    }

    // High-water DRAM churn guard: when L2 DRAM crosses above steady-state eviction high watermark,
    // pause speculative single-session tail prefetches that would evict equally hot pages.
    // Still allow high-value shared prefixes or imminent high-confidence RL group prompts.
    let is_shared_high_value = seg.shared_refs >= 2
        || matches!(
            seg.kind,
            SegmentKind::SharedSystem | SegmentKind::SharedAncestor
        );
    if config.shadow_cost_gating_enabled
        && pressure.l2_utilization >= config.l2_high_water
        && !is_shared_high_value
        && !(is_rl_high_confidence && wait.remaining_ms <= 5_000.0)
    {
        return SegmentPrefetchDecision::Skip {
            reason: "l2_high_watermark_churn_guard",
        };
    }

    // Global shared-L3 contention guard: never crowd active on-demand reads with low-conf prefetch.
    if config.l3_throttle_enabled
        && pressure.active_on_demand_reads > 0
        && pressure.l3_congestion >= 0.70
        && !is_rl_high_confidence
        && wait.confidence < 0.80
    {
        return SegmentPrefetchDecision::Skip {
            reason: "shared_l3_congested",
        };
    }

    // Inequality 1a (Timing - arrives in time): `T_io_queue + T_xfer <= T_use`.
    if t_load_ssd_ms > t_use_ms + 250.0 {
        return SegmentPrefetchDecision::Skip {
            reason: "insufficient_lead_time",
        };
    }

    // Inequality 1b (Timing - survives in L2 until used): `T_use <= T_stay`.
    if t_use_ms > t_stay_ms {
        // If the tool wait itself is much longer than `T_stay`, defer until closer to resume.
        let trigger_window_ms = t_load_ssd_ms + config.prefetch_lead_margin_ms;
        if wait.remaining_ms > trigger_window_ms && t_queue_ms < t_stay_ms {
            return SegmentPrefetchDecision::DeferTooEarly {
                wait_ms: wait.remaining_ms - trigger_window_ms,
            };
        }
        return SegmentPrefetchDecision::Skip {
            reason: "exceeds_l2_stay_time",
        };
    }

    // Rolling lead-time window on external tool wait: don't prefetch 60s early when tool wait
    // is still far away, but never defer an already-arrived/imminent turn (`wait.remaining_ms`
    // within lead window) when `T_use <= T_stay` already guarantees DRAM survival through queue wait.
    let trigger_window_ms = (t_load_ssd_ms + config.prefetch_lead_margin_ms).max(1_500.0);
    if wait.remaining_ms > trigger_window_ms && !is_rl_high_confidence {
        return SegmentPrefetchDecision::DeferTooEarly {
            wait_ms: wait.remaining_ms - trigger_window_ms,
        };
    }

    // Inequality 3 (Expected benefit vs shadow resource costs):
    // `p * dT_saved > C_evict + C_local_bw + C_shared_io`.
    if wait.confidence < config.min_prefetch_confidence {
        return SegmentPrefetchDecision::Skip {
            reason: "low_confidence",
        };
    }
    let critical_path_without_prefetch = t_recomp_ms.min(t_load_ssd_ms);
    let dt_saved_ms = (critical_path_without_prefetch - t_xfer_dram_ms).max(0.0)
        * (seg.shared_refs.max(1) as f64).min(4.0);
    let shadow = telemetry.shadow_costs(worker_url, seg.bytes, config, now);
    // Unshared promotions into a near-full FIFO pool (`occ >= l2_high_water - 0.05`) displace
    // live DRAM blocks and trigger extra victim L3 re-reads later, so they pay full shared-L3
    // cost; shared prefixes (`shared_refs >= 2` / RL groups) or promotions with real DRAM
    // headroom discount the guaranteed `p -> 1.0` component to pacing contention (25%).
    let allow_shared_io_discount = seg.shared_refs >= 2
        || is_rl_high_confidence
        || pressure.l2_utilization < (config.l2_high_water - 0.05).max(config.l2_low_water);
    let effective_shared_io_ms = if allow_shared_io_discount {
        shadow.c_shared_io_ms * (0.25 + 0.75 * (1.0 - wait.confidence.clamp(0.0, 1.0)))
    } else {
        shadow.c_shared_io_ms
    };
    let effective_shadow_ms = shadow.c_evict_ms + shadow.c_local_bw_ms + effective_shared_io_ms;
    if config.shadow_cost_gating_enabled && wait.confidence * dt_saved_ms <= effective_shadow_ms {
        return SegmentPrefetchDecision::Skip {
            reason: "shadow_cost_exceeds_benefit",
        };
    }

    // Dynamic byte budget scaled down smoothly as shared L3 congestion rises.
    let congestion_scale = (1.0 - 0.70 * pressure.l3_congestion).clamp(0.20, 1.0);
    let byte_budget = ((config.global_prefetch_budget_bps as f64 * congestion_scale) as u64)
        .max(seg.bytes.min(512 << 20));
    let priority_class = if is_rl_high_confidence || wait.confidence >= 0.85 {
        PrefetchPriorityClass::High
    } else if seg.shared_refs >= 2 {
        PrefetchPriorityClass::Normal
    } else {
        PrefetchPriorityClass::Background
    };
    let priority_score = ((wait.confidence * dt_saved_ms) / (effective_shadow_ms + 100.0)) as f32;

    SegmentPrefetchDecision::Admit(PrefetchPayload {
        priority_class,
        priority_score,
        byte_budget,
        cancelable: true,
        cancel_token,
        // Delayed GPU binding: preheat shared Mooncake DRAM once; bind worker late on arrival.
        target_scope: PrefetchTargetScope::SharedDram,
    })
}

/// Compute worker-wide adaptive `RECOMPUTE_ADVICE` threshold when shared L3 SSD queue spikes.
///
/// Any SSD-only suffix of length `L <= max_recompute_tokens` satisfies
/// `T_io_queue + T_xfer_ssd(L) >= T_recompute_eff(L)`, so bypassing SSD read and letting
/// GPU prefill recompute that contiguous tail is strictly faster while preserving L1/L2 prefix hits.
/// Clamped at `config.max_recompute_fallback_tokens` (and discounted under deep GPU compute queues)
/// so monolithic 100K+ suffixes never starve Decode ITL.
pub fn compute_worker_recompute_advice(
    worker_url: &str,
    telemetry: &ClusterTelemetry,
    config: &TokenOrchestratorConfig,
    now: Instant,
) -> Option<RecomputeAdvicePayload> {
    if !config.recompute_fallback_enabled {
        return None;
    }
    let pressure = telemetry.pressure(config, now);
    let t_io_q_s = pressure.global_io_queue_ms / 1000.0;
    let prefill_rate = telemetry
        .worker(worker_url)
        .map(|w| w.effective_prefill_tok_per_sec(config, now))
        .unwrap_or(config.default_prefill_tok_per_sec)
        .max(100.0);
    let ssd_bw = telemetry
        .worker(worker_url)
        .map(|w| w.effective_ssd_bw_bps(config, now))
        .unwrap_or(config.default_ssd_bw_bps)
        .max(1e6);

    // Account for GPU compute saturation: when the worker already has a compute queue or
    // nearly full GPU KV cache, extra GPU prefill recompute starves Decode ITL and adds
    // re-offload write pressure — suppress SkipL3Read cleanly until compute headroom returns.
    let worker_snap = telemetry.worker(worker_url).filter(|w| w.is_fresh(now));
    let waiting_reqs = worker_snap.map(|w| w.telemetry.waiting_reqs).unwrap_or(0);
    let gpu_kv_busy = worker_snap
        .and_then(|w| w.telemetry.gpu_kv_usage_ratio)
        .is_some_and(|r| r >= 0.85);
    if waiting_reqs >= 2 || gpu_kv_busy {
        return Some(RecomputeAdvicePayload {
            scope: RecomputeScope::WorkerThreshold,
            decision: RecomputeDecision::AllowL3Read,
            max_recompute_tokens: Some(0),
            dram_only_from_token: None,
            t_io_queue_ms: Some(pressure.global_io_queue_ms),
            prefill_tok_per_sec: Some(prefill_rate),
            ttl_ms: config.min_pin_ttl_ms,
        });
    }
    let gpu_contention_factor = 1.0 + 0.08 * (waiting_reqs as f64);
    let effective_prefill_rate = (prefill_rate / gpu_contention_factor).max(100.0);

    // Solve `t_io_q_s + (L * bytes_per_tok / ssd_bw) >= L / effective_prefill_rate` for `L`:
    //   L * (1/effective_prefill_rate - bytes_per_tok/ssd_bw) <= t_io_q_s
    let recomp_s_per_tok = 1.0 / effective_prefill_rate;
    let ssd_s_per_tok = (config.bytes_per_token as f64) / ssd_bw;

    if pressure.global_io_queue_ms < config.l3_congestion_io_queue_ms * 0.5
        && ssd_s_per_tok < recomp_s_per_tok
    {
        return Some(RecomputeAdvicePayload {
            scope: RecomputeScope::WorkerThreshold,
            decision: RecomputeDecision::AllowL3Read,
            max_recompute_tokens: Some(0),
            dram_only_from_token: None,
            t_io_queue_ms: Some(pressure.global_io_queue_ms),
            prefill_tok_per_sec: Some(effective_prefill_rate),
            ttl_ms: config.min_pin_ttl_ms,
        });
    }

    let cap = config
        .max_recompute_fallback_tokens
        .min(config.max_session_tokens as u64);
    let raw_max_tokens = if ssd_s_per_tok >= recomp_s_per_tok {
        cap
    } else {
        let net_gain_s_per_tok = recomp_s_per_tok - ssd_s_per_tok;
        ((t_io_q_s / net_gain_s_per_tok).floor() as u64).min(cap)
    };
    // Page-align to 64 tokens so cutoffs always land cleanly on storage pages.
    let max_tokens = (raw_max_tokens / 64) * 64;

    if max_tokens == 0 {
        return None;
    }

    Some(RecomputeAdvicePayload {
        scope: RecomputeScope::WorkerThreshold,
        decision: RecomputeDecision::SkipL3Read,
        max_recompute_tokens: Some(max_tokens),
        dram_only_from_token: None,
        t_io_queue_ms: Some(pressure.global_io_queue_ms),
        prefill_tok_per_sec: Some(effective_prefill_rate),
        ttl_ms: (config.planner_tick_ms * 24).clamp(4_000, 12_000),
    })
}

/// Present: Joint Routing + Delayed GPU Binding (`min_w(T_queue(w) + T_load(s, w))`).
///
/// Compares staying on `baseline_worker` vs switching to a less loaded worker `w` in the
/// same shared Mooncake pool. Uses 0ms-lag live backlog with shared pool-calibrated
/// service/prefill rates (immune to per-worker EWMA lag and low-traffic throughput collapse),
/// dampened local bus factor (shared L3 NVMe), strict load-monotonicity (never switches onto
/// a busier worker), and anti-skew rebalancing whenever `baseline_reqs >= best_reqs + 2`.
#[allow(clippy::too_many_arguments)]
pub fn recommend_joint_worker(
    candidates: &[RoutingCandidate<'_>],
    baseline_worker: &str,
    input_tokens: u64,
    prev_worker_l1_hot: bool,
    shared_dram_warm: bool,
    telemetry: &ClusterTelemetry,
    config: &TokenOrchestratorConfig,
    now: Instant,
) -> Option<JointRoutingDecision> {
    if candidates.is_empty() {
        return None;
    }
    let pressure = telemetry.pressure(config, now);
    let prefix_bytes = input_tokens.saturating_mul(config.bytes_per_token);

    // Calibrate shared pool-wide ms-per-request and prefill rate across fresh replicas so
    // lagging per-worker historical EWMAs or low-traffic throughput dips never create
    // positive-feedback herding onto an already-busier worker.
    let mut sum_queue_ms = 0.0f64;
    let mut sum_tele_reqs = 0usize;
    let mut sum_prefill_tps = 0.0f64;
    let mut prefill_tps_count = 0usize;
    for c in candidates {
        if let Some(w) = telemetry.worker(c.worker_url).filter(|w| w.is_fresh(now)) {
            let tele_reqs = w
                .telemetry
                .waiting_reqs
                .saturating_add(w.telemetry.running_reqs) as usize;
            if w.telemetry.t_queue_est_ms > 0.0 && tele_reqs > 0 {
                sum_queue_ms += w.telemetry.t_queue_est_ms;
                sum_tele_reqs = sum_tele_reqs.saturating_add(tele_reqs);
            }
            if let Some(rate) = w.telemetry.prefill_tok_per_sec {
                if rate.is_finite() && rate >= 500.0 {
                    sum_prefill_tps += rate;
                    prefill_tps_count += 1;
                }
            }
        }
    }
    let pool_ms_per_req = if sum_tele_reqs > 0 {
        (sum_queue_ms / sum_tele_reqs as f64).clamp(500.0, 12_000.0)
    } else {
        2_500.0
    };
    let pool_prefill_rate = if prefill_tps_count > 0 {
        (sum_prefill_tps / prefill_tps_count as f64).max(1_000.0)
    } else {
        config.default_prefill_tok_per_sec.max(1_000.0)
    };
    // Prefer 0ms-lag authoritative Router in-flight counts whenever live traffic is present;
    // fall back to telemetry queue gauges only when all Router counters are zero.
    let any_router_inflight = candidates.iter().any(|c| c.router_inflight > 0);

    let live_backlog = |c: &RoutingCandidate<'_>| -> (usize, f64) {
        let live_reqs = if any_router_inflight {
            c.router_inflight
        } else {
            telemetry
                .worker(c.worker_url)
                .filter(|w| w.is_fresh(now))
                .map(|w| {
                    w.telemetry
                        .waiting_reqs
                        .saturating_add(w.telemetry.running_reqs) as usize
                })
                .unwrap_or(0)
        };
        let req_queue_ms = live_reqs as f64 * pool_ms_per_req;
        // Only treat `router_inflight_tokens` as raw tokens when it exceeds per-request counters.
        let token_queue_ms = if c.router_inflight_tokens > c.router_inflight.saturating_mul(32) {
            (c.router_inflight_tokens as f64 * 0.35 / pool_prefill_rate) * 1000.0
        } else {
            0.0
        };
        (live_reqs, req_queue_ms.max(token_queue_ms))
    };

    let eval_cost = |c: &RoutingCandidate<'_>| -> (usize, f64, f64) {
        let (live_reqs, t_queue) = live_backlog(c);
        let local_demand = telemetry
            .worker(c.worker_url)
            .filter(|w| w.is_fresh(now))
            .map(|w| w.telemetry.active_on_demand_reads)
            .unwrap_or(0);
        // L3 NVMe is shared across the pool; keep local PCIe contention adjustment mild (<= 1.10x)
        // so active demand reads never create fake +15-30s penalties that herd traffic away.
        let local_bus_factor = 1.0 + 0.05 * (local_demand.min(2) as f64);

        let t_load = if c.is_previous_worker && prev_worker_l1_hot {
            // Still warm in previous worker's GPU L1.
            0.0
        } else if shared_dram_warm || c.hosts_same_group {
            // Preheated in shared Mooncake DRAM (accessible from ANY compatible worker in pool).
            ((prefix_bytes as f64 / config.default_dram_bw_bps.max(1e6)) * 1000.0)
                * local_bus_factor
        } else {
            let t_ssd = (pressure.global_io_queue_ms
                + (prefix_bytes as f64 / config.default_ssd_bw_bps.max(1e6)) * 1000.0)
                * local_bus_factor;
            let t_rec = (input_tokens as f64 / pool_prefill_rate) * 1000.0;
            t_ssd.min(t_rec)
        };

        // Mild RL prompt-group locality preference so G trajectories coalesce on one worker
        // unless that worker develops a meaningful queue.
        let group_bonus = if c.hosts_same_group { 150.0 } else { 0.0 };
        let total = (t_queue + t_load - group_bonus).max(0.0);
        (live_reqs, t_queue, total)
    };

    let baseline_cand = candidates
        .iter()
        .find(|c| c.worker_url == baseline_worker)
        .unwrap_or(&candidates[0]);
    let (baseline_reqs, baseline_t_queue, baseline_cost) = eval_cost(baseline_cand);

    let mut best_worker = baseline_cand.worker_url;
    let mut best_reqs = baseline_reqs;
    let mut best_cost = baseline_cost;
    for cand in candidates {
        if cand.worker_url == baseline_worker {
            continue;
        }
        let (reqs, t_queue, cost) = eval_cost(cand);
        // Strict load-monotonicity: never switch onto a worker with MORE in-flight requests,
        // or equal in-flight requests without a genuine live token-backlog advantage.
        let load_monotonic = reqs < baseline_reqs
            || (reqs == baseline_reqs
                && (baseline_t_queue - t_queue) >= config.routing_switch_margin_ms);
        if !load_monotonic {
            continue;
        }
        if cost + 1e-6 < best_cost {
            best_cost = cost;
            best_reqs = reqs;
            best_worker = cand.worker_url;
        }
    }

    // Immediate anti-skew rebalance whenever baseline leads by >= 2 in-flight requests
    // (clamping |R_inf(w0) - R_inf(w1)| <= 2); keep full 15% relative hysteresis when
    // balanced within <= 1 request to preserve GPU L1 cache locality.
    let required_margin_ms = if baseline_reqs >= best_reqs.saturating_add(2) {
        config.routing_switch_margin_ms
    } else {
        config.routing_switch_margin_ms.max(0.15 * baseline_cost)
    };
    let should_switch =
        best_worker != baseline_worker && best_cost + required_margin_ms < baseline_cost;
    let chosen = if should_switch {
        best_worker
    } else {
        baseline_worker
    };
    Some(JointRoutingDecision {
        selected_worker: chosen.to_owned(),
        switched_from_baseline: should_switch,
        selected_cost_ms: if should_switch {
            best_cost
        } else {
            baseline_cost
        },
        baseline_cost_ms: baseline_cost,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        estimator::EstimateSource,
        protocol::WorkerTelemetry,
        segment::{slice_hybrid_segments, SemanticBoundaries},
    };

    fn sample_segment(tokens: u64, shared_refs: u32, kind: SegmentKind) -> Segment {
        let pages = (tokens / 64) as usize;
        let hashes = (0..pages).map(|i| format!("{i:064x}")).collect::<Vec<_>>();
        let mut seg = slice_hybrid_segments(
            &hashes,
            64,
            &SemanticBoundaries::default(),
            tokens as usize,
            262_144,
        )
        .remove(0);
        seg.shared_refs = shared_refs;
        seg.kind = kind;
        seg
    }

    #[test]
    fn tier_policy_enforces_bounded_ttl_and_elastic_l2_differentiation() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let mut tele = ClusterTelemetry::new();
        // High L2 pressure: shared system prompt gets PreferDram with bounded TTL;
        // cold exclusive tail with long wait gets DeprioritizeL2.
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.90,
                ..Default::default()
            },
            None,
            now,
        );
        let shared_sys = sample_segment(4_096, 4, SegmentKind::SharedSystem);
        let cold_tail = sample_segment(16_384, 1, SegmentKind::ExclusiveTail);
        let long_wait = WaitEstimate {
            will_return: true,
            remaining_ms: 240_000.0, // far exceeds max_pin_ttl_ms=120_000
            confidence: 0.7,
            survivor_samples: 10,
            source: EstimateSource::ToolClass,
        };
        let p_sys = decide_tier_policy(
            &shared_sys,
            65_536,
            &long_wait,
            "http://w0:30000",
            1,
            &tele,
            &cfg,
            now,
        );
        assert_eq!(p_sys.mode, TierMode::PreferDram);
        assert_eq!(p_sys.ttl_ms, cfg.max_pin_ttl_ms);

        // Cold-start PriorFallback on SharedSystem still grants full bounded max_pin_ttl_ms
        // so first-write Mooncake soft-pin does not expire in 7-10s.
        let cold_prior = WaitEstimate {
            will_return: true,
            remaining_ms: 2_500.0,
            confidence: 0.15,
            survivor_samples: 0,
            source: EstimateSource::PriorFallback,
        };
        let p_sys_cold = decide_tier_policy(
            &shared_sys,
            65_536,
            &cold_prior,
            "http://w0:30000",
            1,
            &tele,
            &cfg,
            now,
        );
        assert_eq!(p_sys_cold.mode, TierMode::PreferDram);
        assert_eq!(p_sys_cold.ttl_ms, cfg.max_pin_ttl_ms);

        // Under warm L2 DRAM (0.83 >= l2_low_water 0.55):
        // - Proven shared prefixes (`shared_refs >= 2`) earn PreferDram (120s bounded TTL);
        // - Unshared single-session HistoryChunk (`shared_refs == 1`, e.g. cache-busted Turn 0)
        //   stays Normal so it never shrinks the active unpinned FIFO pool;
        // - Unshared ExclusiveTail gets DeprioritizeL2!
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.83,
                t_queue_est_ms: 75_000.0,
                ..Default::default()
            },
            None,
            now,
        );
        let hist = sample_segment(16_384, 1, SegmentKind::HistoryChunk);
        let unshared_sys = sample_segment(4_096, 1, SegmentKind::SharedSystem);
        let active_wait = WaitEstimate {
            will_return: true,
            remaining_ms: 2_000.0,
            confidence: 0.55,
            survivor_samples: 12,
            source: EstimateSource::Global,
        };
        let p_hist_warm = decide_tier_policy(
            &hist,
            65_536,
            &active_wait,
            "http://w0:30000",
            1,
            &tele,
            &cfg,
            now,
        );
        assert_eq!(p_hist_warm.mode, TierMode::Normal);
        let p_unshared_sys = decide_tier_policy(
            &unshared_sys,
            65_536,
            &active_wait,
            "http://w0:30000",
            1,
            &tele,
            &cfg,
            now,
        );
        assert_eq!(p_unshared_sys.mode, TierMode::Normal);
        let p_tail_steady = decide_tier_policy(
            &cold_tail,
            65_536,
            &active_wait,
            "http://w0:30000",
            1,
            &tele,
            &cfg,
            now,
        );
        assert_eq!(p_tail_steady.mode, TierMode::DeprioritizeL2);

        // Under cold L2 DRAM (0.40 < l2_low_water 0.55): single-session HistoryChunk elastically
        // uses PreferDram without risking FIFO shrinkage.
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.40,
                t_queue_est_ms: 75_000.0,
                ..Default::default()
            },
            None,
            now,
        );
        let p_hist_cold = decide_tier_policy(
            &hist,
            65_536,
            &active_wait,
            "http://w0:30000",
            1,
            &tele,
            &cfg,
            now,
        );
        assert_eq!(p_hist_cold.mode, TierMode::PreferDram);
        assert!(p_hist_cold.ttl_ms >= 60_000 && p_hist_cold.ttl_ms <= cfg.max_pin_ttl_ms);

        // Model-density invariance: same dimensionless score across 256 KiB/tok and 98 KiB/tok.
        let mut moe_cfg = cfg.clone();
        moe_cfg.bytes_per_token = 98_304;
        let mut hist_moe = hist.clone();
        hist_moe.bytes = hist.token_len() * moe_cfg.bytes_per_token;
        let v_32b = segment_value_score(&hist, 75_000.0, "http://w0:30000", &tele, &cfg, now);
        let v_moe =
            segment_value_score(&hist_moe, 75_000.0, "http://w0:30000", &tele, &moe_cfg, now);
        assert!((v_32b - v_moe).abs() < 1e-6);

        // Restore 0.90 pressure for remaining assertions.
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.90,
                ..Default::default()
            },
            None,
            now,
        );

        let p_tail = decide_tier_policy(
            &cold_tail,
            65_536,
            &long_wait,
            "http://w0:30000",
            1,
            &tele,
            &cfg,
            now,
        );
        assert_eq!(p_tail.mode, TierMode::DeprioritizeL2);

        // FlatCake-style static whole-request split sends even the leading segment of a 64K
        // request to SSD when `static_dram_max_tokens == Some(32768)`.
        let mut flatcake_cfg = cfg.clone();
        flatcake_cfg.static_dram_max_tokens = Some(32_768);
        flatcake_cfg.dynamic_prefetch_enabled = false;
        flatcake_cfg.l2_low_water = 0.0;
        flatcake_cfg.l2_high_water = 0.0;
        let p_flat_long = decide_tier_policy(
            &shared_sys,
            65_536,
            &long_wait,
            "http://w0:30000",
            1,
            &tele,
            &flatcake_cfg,
            now,
        );
        assert_eq!(p_flat_long.mode, TierMode::DeprioritizeL2);
        let p_flat_short = decide_tier_policy(
            &shared_sys,
            16_384,
            &long_wait,
            "http://w0:30000",
            1,
            &tele,
            &flatcake_cfg,
            now,
        );
        assert_eq!(p_flat_short.mode, TierMode::PreferDram);
    }

    #[test]
    fn admission_inequalities_admit_timely_high_conf_and_fallback_to_recompute_on_l3_stall() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let mut tele = ClusterTelemetry::new();
        let seg = sample_segment(16_384, 2, SegmentKind::SharedAncestor); // 4 GiB => ~1.6s SSD, ~1.36s prefill @12k

        // Case 1: Faster SSD or slower prefill (e.g., 4k tok/s => 4.1s recompute vs 1.7s SSD) + timely resume.
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.40,
                t_io_queue_ewma_ms: 100.0,
                prefill_tok_per_sec: Some(4_000.0),
                ..Default::default()
            },
            None,
            now,
        );
        let timely_wait = WaitEstimate {
            will_return: true,
            remaining_ms: 2_500.0,
            confidence: 0.90,
            survivor_samples: 12,
            source: EstimateSource::RlGroup,
        };
        let decision = evaluate_prefetch_admission(
            &seg,
            seg.token_len(),
            &timely_wait,
            "http://w0:30000",
            0,
            true,
            "tok-1".into(),
            &tele,
            &cfg,
            now,
        );
        match decision {
            SegmentPrefetchDecision::Admit(p) => {
                assert_eq!(p.target_scope, PrefetchTargetScope::SharedDram);
                assert_eq!(p.priority_class, PrefetchPriorityClass::High);
            }
            other => panic!("expected Admit, got {other:?}"),
        }

        // Case 2: Severe L3 congestion (`t_io_queue = 15s`) on a single 16K segment => triggers FallbackRecompute!
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.40,
                t_io_queue_ewma_ms: 15_000.0,
                prefill_tok_per_sec: Some(4_000.0),
                ..Default::default()
            },
            None,
            now,
        );
        let congested = evaluate_prefetch_admission(
            &seg,
            seg.token_len(),
            &timely_wait,
            "http://w0:30000",
            0,
            true,
            "tok-2".into(),
            &tele,
            &cfg,
            now,
        );
        assert!(matches!(
            congested,
            SegmentPrefetchDecision::FallbackRecompute { .. }
        ));

        let advice = compute_worker_recompute_advice("http://w0:30000", &tele, &cfg, now).unwrap();
        assert_eq!(advice.decision, RecomputeDecision::SkipL3Read);
        assert_eq!(
            advice.max_recompute_tokens.unwrap(),
            cfg.max_recompute_fallback_tokens
        );
    }

    #[test]
    fn joint_routing_switches_from_overloaded_worker_when_shared_dram_warm() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let mut tele = ClusterTelemetry::new();
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                waiting_reqs: 10,
                t_queue_est_ms: 8_000.0,
                ..Default::default()
            },
            None,
            now,
        );
        tele.update_worker(
            "http://w1:30000",
            "pool",
            WorkerTelemetry {
                waiting_reqs: 0,
                t_queue_est_ms: 50.0,
                ..Default::default()
            },
            None,
            now,
        );
        let cands = [
            RoutingCandidate {
                worker_url: "http://w0:30000",
                router_inflight: 10,
                router_inflight_tokens: 700_000,
                is_previous_worker: true,
                hosts_same_group: false,
            },
            RoutingCandidate {
                worker_url: "http://w1:30000",
                router_inflight: 0,
                router_inflight_tokens: 0,
                is_previous_worker: false,
                hosts_same_group: false,
            },
        ];
        let pick = recommend_joint_worker(
            &cands,
            "http://w0:30000",
            32_768,
            true, // L1 hot on w0, BUT w0 has an 8s queue!
            true, // warm in shared Mooncake DRAM => w1 loads in ~330ms!
            &tele,
            &cfg,
            now,
        )
        .unwrap();
        assert_eq!(pick.selected_worker, "http://w1:30000");
        assert!(pick.switched_from_baseline);
    }

    #[test]
    fn l2_high_watermark_churn_guard_allows_steady_band_and_blocks_over_watermark() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let mut tele = ClusterTelemetry::new();
        // Post-eviction dip (0.805 < 0.86 high watermark) with deep queue:
        // arriving/queued turn (`wait=0, p=1.0`, 96K total prompt, T_stay=500s) MUST admit!
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.805,
                dram_capacity_bytes: 192 * (1 << 30),
                dram_eviction_rate_bps: 300_000_000.0, // T_stay ~ 580s >> T_queue 80s
                waiting_reqs: 8,
                t_queue_est_ms: 80_000.0,
                t_io_queue_ewma_ms: 800.0,
                local_load_bw_bps: 2_200_000_000.0,
                active_on_demand_reads: 1,
                prefill_tok_per_sec: Some(5_500.0),
                ..Default::default()
            },
            None,
            now,
        );
        let arrived = WaitEstimate {
            will_return: true,
            remaining_ms: 0.0,
            confidence: 1.0,
            survivor_samples: 1,
            source: EstimateSource::Session,
        };
        let hist = sample_segment(16_384, 1, SegmentKind::HistoryChunk);
        assert!(
            dram_xfer_ms(hist.bytes, "http://w0:30000", &tele, &cfg, now) < 300.0,
            "dram_xfer_ms must use DRAM bus speed, not slow SSD local_load_bw_bps"
        );
        let d_post_evict_dip = evaluate_prefetch_admission(
            &hist,
            98_304,
            &arrived,
            "http://w0:30000",
            8,
            false,
            "tok-dip".into(),
            &tele,
            &cfg,
            now,
        );
        assert!(
            matches!(d_post_evict_dip, SegmentPrefetchDecision::Admit(_)),
            "expected Admit in post-eviction dip (0.805) during queue wait, got {d_post_evict_dip:?}"
        );

        // Upper half of FIFO eviction band (0.835 with active evictions): true physical
        // 1-for-1 FIFO victim displacement cost `C_evict` MUST block unshared (`shared_refs=1`)
        // queued-arrival promotions (preventing 46-eviction churn!), while STILL admitting
        // genuinely shared segments (`shared_refs >= 2`) whose 2x-4x savings beat 1x displacement!
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.835,
                dram_capacity_bytes: 192 * (1 << 30),
                dram_eviction_rate_bps: 300_000_000.0,
                waiting_reqs: 6,
                t_queue_est_ms: 75_000.0,
                t_io_queue_ewma_ms: 800.0,
                local_load_bw_bps: 2_200_000_000.0,
                active_on_demand_reads: 1,
                prefill_tok_per_sec: Some(5_500.0),
                ..Default::default()
            },
            None,
            now,
        );
        let d_unshared_full = evaluate_prefetch_admission(
            &hist,
            49_152,
            &arrived,
            "http://w0:30000",
            6,
            false,
            "tok-unshared-full".into(),
            &tele,
            &cfg,
            now,
        );
        assert_eq!(
            d_unshared_full,
            SegmentPrefetchDecision::Skip {
                reason: "shadow_cost_exceeds_benefit"
            },
            "unshared queued promotion at 0.835 under active FIFO evictions must be gated by C_evict"
        );
        let shared_hist = sample_segment(16_384, 2, SegmentKind::SharedAncestor);
        let d_shared_full = evaluate_prefetch_admission(
            &shared_hist,
            49_152,
            &arrived,
            "http://w0:30000",
            6,
            false,
            "tok-shared-full".into(),
            &tele,
            &cfg,
            now,
        );
        assert!(
            matches!(d_shared_full, SegmentPrefetchDecision::Admit(_)),
            "shared segment (shared_refs=2) at 0.835 must still Admit (2x savings > 1x displacement), got {d_shared_full:?}"
        );
        let low_conf_spec = WaitEstimate {
            will_return: true,
            remaining_ms: 1_500.0,
            confidence: 0.25,
            survivor_samples: 6,
            source: EstimateSource::Global,
        };
        let d_low_conf = evaluate_prefetch_admission(
            &hist,
            49_152,
            &low_conf_spec,
            "http://w0:30000",
            6,
            false,
            "tok-low-conf".into(),
            &tele,
            &cfg,
            now,
        );
        assert_eq!(
            d_low_conf,
            SegmentPrefetchDecision::Skip {
                reason: "shadow_cost_exceeds_benefit"
            }
        );

        // Above high watermark (0.88 >= 0.86): exclusive tail is blocked while shared prefix still admits.
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.88,
                t_io_queue_ewma_ms: 80.0,
                prefill_tok_per_sec: Some(4_000.0),
                ..Default::default()
            },
            None,
            now,
        );
        let wait = WaitEstimate {
            will_return: true,
            remaining_ms: 2_200.0,
            confidence: 0.85,
            survivor_samples: 12,
            source: EstimateSource::ToolClass,
        };
        let tail = sample_segment(16_384, 1, SegmentKind::ExclusiveTail);
        let d_tail = evaluate_prefetch_admission(
            &tail,
            tail.token_len(),
            &wait,
            "http://w0:30000",
            0,
            false,
            "tok-tail".into(),
            &tele,
            &cfg,
            now,
        );
        assert_eq!(
            d_tail,
            SegmentPrefetchDecision::Skip {
                reason: "l2_high_watermark_churn_guard"
            }
        );

        let shared = sample_segment(8_192, 4, SegmentKind::SharedSystem);
        let d_shared = evaluate_prefetch_admission(
            &shared,
            shared.token_len(),
            &wait,
            "http://w0:30000",
            0,
            false,
            "tok-shared".into(),
            &tele,
            &cfg,
            now,
        );
        assert!(matches!(d_shared, SegmentPrefetchDecision::Admit(_)));
    }

    #[test]
    fn recompute_advice_caps_at_4k_and_suppresses_when_gpu_busy() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let mut tele = ClusterTelemetry::new();
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                t_io_queue_ewma_ms: 6_330.0,
                prefill_tok_per_sec: Some(5_500.0),
                waiting_reqs: 0,
                gpu_kv_usage_ratio: Some(0.50),
                ..Default::default()
            },
            None,
            now,
        );
        let idle_gpu =
            compute_worker_recompute_advice("http://w0:30000", &tele, &cfg, now).unwrap();
        assert_eq!(idle_gpu.decision, RecomputeDecision::SkipL3Read);
        assert_eq!(idle_gpu.max_recompute_tokens.unwrap(), 4_096);

        // When worker GPU is compute-busy (waiting_reqs >= 2), suppress SkipL3Read cleanly.
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                t_io_queue_ewma_ms: 6_330.0,
                prefill_tok_per_sec: Some(5_500.0),
                waiting_reqs: 4,
                gpu_kv_usage_ratio: Some(0.70),
                ..Default::default()
            },
            None,
            now,
        );
        let busy_gpu =
            compute_worker_recompute_advice("http://w0:30000", &tele, &cfg, now).unwrap();
        assert_eq!(busy_gpu.decision, RecomputeDecision::AllowL3Read);
        assert_eq!(busy_gpu.max_recompute_tokens, Some(0));

        // High GPU KV occupancy (>= 0.85) also suppresses SkipL3Read.
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                t_io_queue_ewma_ms: 6_330.0,
                prefill_tok_per_sec: Some(5_500.0),
                waiting_reqs: 0,
                gpu_kv_usage_ratio: Some(0.88),
                ..Default::default()
            },
            None,
            now,
        );
        let kv_busy = compute_worker_recompute_advice("http://w0:30000", &tele, &cfg, now).unwrap();
        assert_eq!(kv_busy.decision, RecomputeDecision::AllowL3Read);
    }

    #[test]
    fn joint_routing_preserves_locality_on_balanced_load_and_blocks_ewma_herding() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let mut tele = ClusterTelemetry::new();
        // Lagging historical EWMA differs (90s vs 70s), while live queues are balanced (12 vs 11).
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                waiting_reqs: 8,
                running_reqs: 4,
                t_queue_est_ms: 90_000.0,
                ..Default::default()
            },
            None,
            now,
        );
        tele.update_worker(
            "http://w1:30000",
            "pool",
            WorkerTelemetry {
                waiting_reqs: 7,
                running_reqs: 4,
                t_queue_est_ms: 70_000.0,
                ..Default::default()
            },
            None,
            now,
        );
        let balanced = [
            RoutingCandidate {
                worker_url: "http://w0:30000",
                router_inflight: 12,
                router_inflight_tokens: 12,
                is_previous_worker: true,
                hosts_same_group: false,
            },
            RoutingCandidate {
                worker_url: "http://w1:30000",
                router_inflight: 11,
                router_inflight_tokens: 11,
                is_previous_worker: false,
                hosts_same_group: false,
            },
        ];
        let stay = recommend_joint_worker(
            &balanced,
            "http://w0:30000",
            65_536,
            false,
            true,
            &tele,
            &cfg,
            now,
        )
        .unwrap();
        assert_eq!(stay.selected_worker, "http://w0:30000");
        assert!(!stay.switched_from_baseline);

        // Once real skew develops (14 vs 10 -> > 15% improvement + backlog advantage), switch cleanly!
        let skewed = [
            RoutingCandidate {
                worker_url: "http://w0:30000",
                router_inflight: 14,
                router_inflight_tokens: 14,
                is_previous_worker: true,
                hosts_same_group: false,
            },
            RoutingCandidate {
                worker_url: "http://w1:30000",
                router_inflight: 10,
                router_inflight_tokens: 10,
                is_previous_worker: false,
                hosts_same_group: false,
            },
        ];
        let switch = recommend_joint_worker(
            &skewed,
            "http://w0:30000",
            65_536,
            false,
            true,
            &tele,
            &cfg,
            now,
        )
        .unwrap();
        assert_eq!(switch.selected_worker, "http://w1:30000");
        assert!(switch.switched_from_baseline);

        // Strict anti-herding: NEVER switch from a lighter worker (3 reqs, noisy low prefill_tps,
        // active demand reads) onto a busier worker (16 reqs), and rebalance immediately at +2 diff!
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                waiting_reqs: 2,
                running_reqs: 1,
                t_queue_est_ms: 85_000.0,
                t_io_queue_ewma_ms: 6_000.0,
                active_on_demand_reads: 3,
                prefill_tok_per_sec: Some(500.0),
                ..Default::default()
            },
            None,
            now,
        );
        tele.update_worker(
            "http://w1:30000",
            "pool",
            WorkerTelemetry {
                waiting_reqs: 12,
                running_reqs: 4,
                t_queue_est_ms: 60_000.0,
                t_io_queue_ewma_ms: 6_000.0,
                active_on_demand_reads: 0,
                prefill_tok_per_sec: Some(12_000.0),
                ..Default::default()
            },
            None,
            now,
        );
        let anti_herd = [
            RoutingCandidate {
                worker_url: "http://w0:30000",
                router_inflight: 3,
                router_inflight_tokens: 300_000,
                is_previous_worker: true,
                hosts_same_group: false,
            },
            RoutingCandidate {
                worker_url: "http://w1:30000",
                router_inflight: 16,
                router_inflight_tokens: 900_000,
                is_previous_worker: false,
                hosts_same_group: false,
            },
        ];
        let keep_light = recommend_joint_worker(
            &anti_herd,
            "http://w0:30000",
            65_536,
            false,
            false,
            &tele,
            &cfg,
            now,
        )
        .unwrap();
        assert_eq!(keep_light.selected_worker, "http://w0:30000");
        assert!(!keep_light.switched_from_baseline);

        // +2 request skew (13 vs 11) immediately triggers anti-skew rebalance (clamps |diff| <= 2).
        let plus_two = [
            RoutingCandidate {
                worker_url: "http://w0:30000",
                router_inflight: 13,
                router_inflight_tokens: 650_000,
                is_previous_worker: true,
                hosts_same_group: false,
            },
            RoutingCandidate {
                worker_url: "http://w1:30000",
                router_inflight: 11,
                router_inflight_tokens: 550_000,
                is_previous_worker: false,
                hosts_same_group: false,
            },
        ];
        let rebal = recommend_joint_worker(
            &plus_two,
            "http://w0:30000",
            65_536,
            false,
            true,
            &tele,
            &cfg,
            now,
        )
        .unwrap();
        assert_eq!(rebal.selected_worker, "http://w1:30000");
        assert!(rebal.switched_from_baseline);
    }

    #[test]
    fn joint_routing_breaks_token_skew_even_when_request_counts_match() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let tele = ClusterTelemetry::new();
        let cands = [
            RoutingCandidate {
                worker_url: "http://w0:30000",
                router_inflight: 4,
                router_inflight_tokens: 400_000,
                is_previous_worker: false,
                hosts_same_group: false,
            },
            RoutingCandidate {
                worker_url: "http://w1:30000",
                router_inflight: 4,
                router_inflight_tokens: 50_000,
                is_previous_worker: false,
                hosts_same_group: false,
            },
        ];
        let pick = recommend_joint_worker(
            &cands,
            "http://w0:30000",
            32_768,
            false,
            true,
            &tele,
            &cfg,
            now,
        )
        .unwrap();
        assert_eq!(pick.selected_worker, "http://w1:30000");
        assert!(pick.switched_from_baseline);
    }
}
