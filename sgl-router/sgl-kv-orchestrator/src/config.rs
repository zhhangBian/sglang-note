// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::{protocol::MAX_TIME_MS, session_index::SessionLimits};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TokenOrchestratorConfig {
    /// Master switch for TokenOrchestrator Past/Present/Future scheduling.
    /// Defaults to false so legacy RFC #45189 deployments keep identical behavior.
    #[serde(default)]
    pub enabled: bool,
    /// Maximum context length tracked per session (supports 128K-512K contexts).
    #[serde(default = "default_max_session_tokens")]
    pub max_session_tokens: usize,
    /// Fixed chunk size (in tokens, rounded to page boundary) for hybrid segment slicing.
    #[serde(default = "default_segment_chunk_tokens")]
    pub segment_chunk_tokens: usize,
    /// Upper bound on heuristic shared system-prompt prefix when not explicitly signaled.
    #[serde(default = "default_system_prompt_max_tokens")]
    pub system_prompt_max_tokens: usize,
    /// Hard upper bound on DRAM soft-pin TTL (ms); prevents permanent priority distortion.
    #[serde(default = "default_max_pin_ttl_ms")]
    pub max_pin_ttl_ms: u64,
    /// Minimum DRAM soft-pin TTL (ms).
    #[serde(default = "default_min_pin_ttl_ms")]
    pub min_pin_ttl_ms: u64,
    /// Enable joint routing + delayed GPU binding (`min_w(T_queue(w) + T_load(s,w))`).
    #[serde(default = "default_true")]
    pub joint_routing_enabled: bool,
    /// Hysteresis margin (ms) before switching away from a session's previous worker.
    #[serde(default = "default_routing_switch_margin_ms")]
    pub routing_switch_margin_ms: f64,
    /// Enable L3 congestion recompute fallback (`RECOMPUTE_ADVICE`).
    #[serde(default = "default_true")]
    pub recompute_fallback_enabled: bool,
    /// Enable piggybacked `x-kv-orchestrator-feedback` HTTP response header.
    #[serde(default = "default_true")]
    pub bidirectional_feedback_enabled: bool,
    /// Explicitly allow Harness-supplied ideal-timing fields for paper ablations.
    /// MUST stay false in online deployments.
    #[serde(default, alias = "allow_oracle_timing")]
    pub allow_ideal_timing: bool,
    /// Estimated KV cache bytes per token across all layers (e.g. 262,144 B for Qwen3-32B BF16).
    #[serde(default = "default_bytes_per_token")]
    pub bytes_per_token: u64,
    /// Fallback prefill throughput (tokens/s) used for `T_recompute` before telemetry arrives.
    #[serde(default = "default_prefill_tok_per_sec")]
    pub default_prefill_tok_per_sec: f64,
    /// Fallback shared L3 SSD read bandwidth (bytes/s) per stream before telemetry arrives.
    #[serde(default = "default_ssd_bw_bps")]
    pub default_ssd_bw_bps: f64,
    /// Fallback L2 DRAM -> GPU load bandwidth (bytes/s) before telemetry arrives.
    #[serde(default = "default_dram_bw_bps")]
    pub default_dram_bw_bps: f64,
    /// Cluster-wide background prefetch byte budget per second across all workers.
    #[serde(default = "default_global_prefetch_budget_bps")]
    pub global_prefetch_budget_bps: u64,
    /// Maximum concurrent background prefetch segments per worker.
    #[serde(default = "default_per_worker_prefetch_concurrency")]
    pub per_worker_prefetch_concurrency: usize,
    /// L2 DRAM occupancy threshold where high-water eviction pressure kicks in.
    #[serde(default = "default_l2_high_water")]
    pub l2_high_water: f64,
    /// L2 DRAM occupancy threshold below which long high-value segments elastically use DRAM.
    #[serde(default = "default_l2_low_water")]
    pub l2_low_water: f64,
    /// Shared L3 IO queue delay (ms) corresponding to moderate congestion (~0.25).
    #[serde(default = "default_l3_congestion_io_queue_ms")]
    pub l3_congestion_io_queue_ms: f64,
    /// Shared L3 IO queue delay (ms) corresponding to full congestion (1.0).
    #[serde(default = "default_l3_high_congestion_io_queue_ms")]
    pub l3_high_congestion_io_queue_ms: f64,
    /// Minimum estimator confidence `p(tau)` required before admitting speculative online prefetch.
    #[serde(default = "default_min_prefetch_confidence")]
    pub min_prefetch_confidence: f64,
    /// Lead-time safety margin (ms) before predicted use to start SSD->DRAM prefetch.
    #[serde(default = "default_prefetch_lead_margin_ms")]
    pub prefetch_lead_margin_ms: f64,
    /// Shadow-price weight (ms per GiB at full L2 pressure) for `C_evict`.
    #[serde(default = "default_shadow_evict_weight_ms")]
    pub shadow_evict_weight_ms: f64,
    /// Shadow-price weight (ms per second of local bus transfer) for `C_local_bw`.
    #[serde(default = "default_shadow_local_bw_weight_ms")]
    pub shadow_local_bw_weight_ms: f64,
    /// Shadow-price weight (ms per second of shared L3 SSD I/O) for `C_shared_io`.
    #[serde(default = "default_shadow_shared_io_weight_ms")]
    pub shadow_shared_io_weight_ms: f64,
    /// Fraction of cluster L2 DRAM within which remaining RL trajectories trigger `suppress_l3_write`.
    #[serde(default = "default_rl_suppress_l3_headroom_ratio")]
    pub rl_suppress_l3_headroom_ratio: f64,
    /// Rolling future re-evaluation cadence (ms).
    #[serde(default = "default_planner_tick_ms")]
    pub planner_tick_ms: u64,
    /// Rolling tool-wait sample window per key.
    #[serde(default = "default_estimator_window_size")]
    pub estimator_window_size: usize,
    /// Maximum hot prefixes exposed in `x-kv-orchestrator-feedback`.
    #[serde(default = "default_max_hot_prefixes")]
    pub max_hot_prefixes: usize,
    /// Maximum evicted sessions exposed in `x-kv-orchestrator-feedback`.
    #[serde(default = "default_max_evicted_sessions")]
    pub max_evicted_sessions: usize,
    /// Enable shadow-cost admission gating (`p * dT_saved > C_evict + C_local_bw + C_shared_io`).
    /// Set false only for TripleKV-style ablation.
    #[serde(default = "default_true")]
    pub shadow_cost_gating_enabled: bool,
    /// Enable global shared-L3 contention throttling of background prefetches.
    /// Set false only for TripleKV-style ablation.
    #[serde(default = "default_true")]
    pub l3_throttle_enabled: bool,
    /// Enable dynamic L3->L2 prefetching during tool waits.
    /// Set false only for FlatCake/BraidKV-style static-tiering ablation.
    #[serde(default = "default_true")]
    pub dynamic_prefetch_enabled: bool,
    /// Optional static context-length cutoff (tokens) for FlatCake/BraidKV-style ablation:
    /// when `Some(limit)`, contexts `<= limit` get `prefer_dram` and `> limit` get `deprioritize_l2`.
    #[serde(default)]
    pub static_dram_max_tokens: Option<u64>,
    /// Upper cap on SSD-only suffix length (tokens) allowed to fall back to GPU recompute
    /// under `RECOMPUTE_ADVICE`, protecting GPU compute and Decode ITL from monolithic 100K+ recomputes.
    #[serde(default = "default_max_recompute_fallback_tokens")]
    pub max_recompute_fallback_tokens: u64,
    /// Hard upper bound on fraction of cluster Mooncake L2 DRAM allowed to be actively
    /// soft-pinned (`PreferDram`) across all sessions, preventing soft-pin starvation.
    #[serde(default = "default_max_soft_pin_dram_ratio")]
    pub max_soft_pin_dram_ratio: f64,
    /// Enable Router-side Denning Working-Set Cohort Admission & Cache-Resident Dispatch Gate
    /// (active when `enabled && joint_routing_enabled && dispatch_gate_enabled`).
    #[serde(default = "default_true")]
    pub dispatch_gate_enabled: bool,
    /// Base active execution concurrency cap per worker inside the Dispatch Gate.
    #[serde(default = "default_dispatch_max_active_per_worker")]
    pub dispatch_max_active_per_worker: usize,
    /// One-at-a-time anti-starvation aging deadline (ms) for waiting non-cohort sessions.
    #[serde(default = "default_dispatch_aging_deadline_ms")]
    pub dispatch_aging_deadline_ms: u64,
    /// Optional hard-aging Tail SLA deadline (ms). Defaults to `0` (disabled, preserving the
    /// L1 working-set cohort without preempting L1Hot or exceeding `base_cap`); when `>= 100`,
    /// opts into one-at-a-time hard-aging preemption (`p3d` ablation knob).
    #[serde(default = "default_dispatch_hard_aging_deadline_ms")]
    pub dispatch_hard_aging_deadline_ms: u64,
    /// Idle window (ms) during which a session stays a member of its worker's active cohort.
    #[serde(default = "default_dispatch_cohort_idle_timeout_ms")]
    pub dispatch_cohort_idle_timeout_ms: u64,
    /// Short grace window (ms) protecting L1-hot sessions mid-tool-call from cold expansion.
    #[serde(default = "default_dispatch_l1_sleeping_grace_ms")]
    pub dispatch_l1_sleeping_grace_ms: u64,
    /// Fallback per-worker GPU L1 KV token window before live `gpu_kv_total_tokens` arrives.
    #[serde(default = "default_dispatch_l1_token_window")]
    pub dispatch_l1_token_window: u64,
}

impl Default for TokenOrchestratorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_session_tokens: default_max_session_tokens(),
            segment_chunk_tokens: default_segment_chunk_tokens(),
            system_prompt_max_tokens: default_system_prompt_max_tokens(),
            max_pin_ttl_ms: default_max_pin_ttl_ms(),
            min_pin_ttl_ms: default_min_pin_ttl_ms(),
            joint_routing_enabled: true,
            routing_switch_margin_ms: default_routing_switch_margin_ms(),
            recompute_fallback_enabled: true,
            bidirectional_feedback_enabled: true,
            allow_ideal_timing: false,
            bytes_per_token: default_bytes_per_token(),
            default_prefill_tok_per_sec: default_prefill_tok_per_sec(),
            default_ssd_bw_bps: default_ssd_bw_bps(),
            default_dram_bw_bps: default_dram_bw_bps(),
            global_prefetch_budget_bps: default_global_prefetch_budget_bps(),
            per_worker_prefetch_concurrency: default_per_worker_prefetch_concurrency(),
            l2_high_water: default_l2_high_water(),
            l2_low_water: default_l2_low_water(),
            l3_congestion_io_queue_ms: default_l3_congestion_io_queue_ms(),
            l3_high_congestion_io_queue_ms: default_l3_high_congestion_io_queue_ms(),
            min_prefetch_confidence: default_min_prefetch_confidence(),
            prefetch_lead_margin_ms: default_prefetch_lead_margin_ms(),
            shadow_evict_weight_ms: default_shadow_evict_weight_ms(),
            shadow_local_bw_weight_ms: default_shadow_local_bw_weight_ms(),
            shadow_shared_io_weight_ms: default_shadow_shared_io_weight_ms(),
            rl_suppress_l3_headroom_ratio: default_rl_suppress_l3_headroom_ratio(),
            planner_tick_ms: default_planner_tick_ms(),
            estimator_window_size: default_estimator_window_size(),
            max_hot_prefixes: default_max_hot_prefixes(),
            max_evicted_sessions: default_max_evicted_sessions(),
            shadow_cost_gating_enabled: true,
            l3_throttle_enabled: true,
            dynamic_prefetch_enabled: true,
            static_dram_max_tokens: None,
            max_recompute_fallback_tokens: default_max_recompute_fallback_tokens(),
            max_soft_pin_dram_ratio: default_max_soft_pin_dram_ratio(),
            dispatch_gate_enabled: true,
            dispatch_max_active_per_worker: default_dispatch_max_active_per_worker(),
            dispatch_aging_deadline_ms: default_dispatch_aging_deadline_ms(),
            dispatch_hard_aging_deadline_ms: default_dispatch_hard_aging_deadline_ms(),
            dispatch_cohort_idle_timeout_ms: default_dispatch_cohort_idle_timeout_ms(),
            dispatch_l1_sleeping_grace_ms: default_dispatch_l1_sleeping_grace_ms(),
            dispatch_l1_token_window: default_dispatch_l1_token_window(),
        }
    }
}

impl TokenOrchestratorConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.max_session_tokens >= 64
                && self.segment_chunk_tokens >= 64
                && self.segment_chunk_tokens <= self.max_session_tokens,
            "segment_chunk_tokens must be in 64..=max_session_tokens"
        );
        anyhow::ensure!(
            self.min_pin_ttl_ms > 0
                && self.min_pin_ttl_ms <= self.max_pin_ttl_ms
                && self.max_pin_ttl_ms <= MAX_TIME_MS,
            "pin TTL bounds must be positive and ordered"
        );
        anyhow::ensure!(
            self.bytes_per_token > 0
                && self.default_prefill_tok_per_sec > 0.0
                && self.default_ssd_bw_bps > 0.0
                && self.default_dram_bw_bps > 0.0
                && self.global_prefetch_budget_bps > 0
                && self.per_worker_prefetch_concurrency > 0
                && self.planner_tick_ms > 0
                && self.estimator_window_size >= 8
                && self.dispatch_max_active_per_worker > 0
                && self.dispatch_aging_deadline_ms >= 100
                && (self.dispatch_hard_aging_deadline_ms == 0
                    || self.dispatch_hard_aging_deadline_ms >= 100)
                && self.dispatch_l1_token_window >= 64,
            "token_orchestrator rates and budgets must be positive"
        );
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.l2_low_water)
                && (0.0..=1.0).contains(&self.l2_high_water)
                && self.l2_low_water <= self.l2_high_water
                && (0.0..=1.0).contains(&self.min_prefetch_confidence)
                && (0.0..=0.80).contains(&self.max_soft_pin_dram_ratio)
                && self.l3_congestion_io_queue_ms > 0.0
                && self.l3_high_congestion_io_queue_ms >= self.l3_congestion_io_queue_ms,
            "token_orchestrator watermarks and thresholds must be valid"
        );
        Ok(())
    }
}

fn default_true() -> bool {
    true
}
fn default_max_session_tokens() -> usize {
    524_288
}
fn default_segment_chunk_tokens() -> usize {
    16_384
}
fn default_system_prompt_max_tokens() -> usize {
    8_192
}
fn default_max_pin_ttl_ms() -> u64 {
    120_000
}
fn default_min_pin_ttl_ms() -> u64 {
    2_000
}
fn default_routing_switch_margin_ms() -> f64 {
    4_000.0
}
fn default_bytes_per_token() -> u64 {
    262_144
}
fn default_prefill_tok_per_sec() -> f64 {
    5_500.0
}
fn default_max_recompute_fallback_tokens() -> u64 {
    4_096
}
fn default_max_soft_pin_dram_ratio() -> f64 {
    0.45
}
fn default_dispatch_max_active_per_worker() -> usize {
    4
}
fn default_dispatch_aging_deadline_ms() -> u64 {
    60_000
}
fn default_dispatch_hard_aging_deadline_ms() -> u64 {
    0
}
fn default_dispatch_cohort_idle_timeout_ms() -> u64 {
    45_000
}
fn default_dispatch_l1_sleeping_grace_ms() -> u64 {
    8_000
}
fn default_dispatch_l1_token_window() -> u64 {
    262_144
}
fn default_ssd_bw_bps() -> f64 {
    2_500_000_000.0
}
fn default_dram_bw_bps() -> f64 {
    25_000_000_000.0
}
fn default_global_prefetch_budget_bps() -> u64 {
    4_000_000_000
}
fn default_per_worker_prefetch_concurrency() -> usize {
    2
}
fn default_l2_high_water() -> f64 {
    0.86
}
fn default_l2_low_water() -> f64 {
    0.55
}
fn default_l3_congestion_io_queue_ms() -> f64 {
    2_000.0
}
fn default_l3_high_congestion_io_queue_ms() -> f64 {
    8_000.0
}
fn default_min_prefetch_confidence() -> f64 {
    0.25
}
fn default_prefetch_lead_margin_ms() -> f64 {
    1_500.0
}
fn default_shadow_evict_weight_ms() -> f64 {
    500.0
}
fn default_shadow_local_bw_weight_ms() -> f64 {
    300.0
}
fn default_shadow_shared_io_weight_ms() -> f64 {
    800.0
}
fn default_rl_suppress_l3_headroom_ratio() -> f64 {
    0.85
}
fn default_planner_tick_ms() -> u64 {
    250
}
fn default_estimator_window_size() -> usize {
    256
}
fn default_max_hot_prefixes() -> usize {
    8
}
fn default_max_evicted_sessions() -> usize {
    8
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrchestrationConfig {
    /// Trusted single-tenant caller, never accepted from a request body.
    pub caller_id: String,
    /// Required on lifecycle and control routes. Supply through a protected config file.
    pub control_bearer: String,
    /// One private ROUTER endpoint. Receivers authenticate each frame.
    pub hint_endpoint: String,
    pub hint_secret: String,
    #[serde(default = "default_budget")]
    pub max_prefetch_objects: usize,
    pub queue_capacity: usize,
    pub max_operations: usize,
    pub max_workers: usize,
    pub max_engine_bytes: usize,
    pub rpc_timeout_ms: u64,
    pub poll_ms: u64,
    pub operation_ttl_ms: u64,
    #[serde(default = "default_session_idle")]
    pub session_idle_ms: u64,
    pub limits: SessionLimits,
    #[serde(default)]
    pub token_orchestrator: TokenOrchestratorConfig,
}

impl std::fmt::Debug for OrchestrationConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OrchestrationConfig")
            .field("caller_id", &self.caller_id)
            .field("queue_capacity", &self.queue_capacity)
            .field("max_operations", &self.max_operations)
            .finish_non_exhaustive()
    }
}

fn default_session_idle() -> u64 {
    30 * 60 * 1000
}

fn default_budget() -> usize {
    4096
}

impl OrchestrationConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.caller_id.is_empty()
                && self.caller_id.len() <= 128
                && !self.control_bearer.is_empty()
                && !self.hint_secret.is_empty()
                && self.hint_endpoint.starts_with("tcp://")
                && self.max_prefetch_objects > 0,
            "orchestration caller/bearer required"
        );
        anyhow::ensure!(
            self.queue_capacity > 0
                && self.max_operations > 0
                && self.max_workers > 0
                && self.max_engine_bytes > 0
                && self.rpc_timeout_ms > 0
                && self.poll_ms > 0
                && (1..=MAX_TIME_MS).contains(&self.session_idle_ms)
                && self.operation_ttl_ms > 0
                && self.operation_ttl_ms <= MAX_TIME_MS
                && self.rpc_timeout_ms <= MAX_TIME_MS
                && self.poll_ms <= self.operation_ttl_ms,
            "orchestration budgets must be positive"
        );
        anyhow::ensure!(
            self.limits.max_identifier_bytes >= 128 && self.limits.max_identifier_bytes <= 256,
            "orchestration identifiers require 128..256 bytes"
        );
        self.token_orchestrator.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn all_baseline_profiles_deserialize_and_validate_cleanly() {
        let profiles = [
            json!({"enabled": false, "joint_routing_enabled": false, "recompute_fallback_enabled": false, "bidirectional_feedback_enabled": false, "allow_ideal_timing": false}),
            json!({"enabled": true, "joint_routing_enabled": false, "recompute_fallback_enabled": false, "bidirectional_feedback_enabled": false, "allow_ideal_timing": false, "shadow_cost_gating_enabled": false, "l3_throttle_enabled": false, "per_worker_prefetch_concurrency": 16, "global_prefetch_budget_bps": 100000000000u64, "min_prefetch_confidence": 0.0, "shadow_evict_weight_ms": 0.0, "shadow_local_bw_weight_ms": 0.0, "shadow_shared_io_weight_ms": 0.0}),
            json!({"enabled": true, "joint_routing_enabled": false, "recompute_fallback_enabled": false, "bidirectional_feedback_enabled": false, "allow_ideal_timing": false, "dynamic_prefetch_enabled": false, "static_dram_max_tokens": 32768, "min_prefetch_confidence": 1.0, "l2_low_water": 0.0, "l2_high_water": 0.0}),
            json!({"enabled": true, "joint_routing_enabled": true, "recompute_fallback_enabled": true, "bidirectional_feedback_enabled": false, "allow_ideal_timing": false, "segment_chunk_tokens": 16384, "max_session_tokens": 524288}),
            json!({"enabled": true, "joint_routing_enabled": true, "recompute_fallback_enabled": true, "bidirectional_feedback_enabled": true, "allow_ideal_timing": false, "segment_chunk_tokens": 16384, "max_session_tokens": 524288}),
            json!({"enabled": true, "joint_routing_enabled": true, "recompute_fallback_enabled": true, "bidirectional_feedback_enabled": true, "allow_ideal_timing": true, "segment_chunk_tokens": 16384, "max_session_tokens": 524288}),
        ];
        for profile in profiles {
            let cfg: TokenOrchestratorConfig = serde_json::from_value(profile).unwrap();
            cfg.validate().unwrap();
        }
    }
}
