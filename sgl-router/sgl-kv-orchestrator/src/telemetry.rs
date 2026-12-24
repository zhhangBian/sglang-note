// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Shared lock-friendly cluster telemetry state, derived shadow prices (`C_evict`,
//! `C_local_bw`, `C_shared_io`), and hot-prefix / evicted-session tracking.

use crate::{
    config::TokenOrchestratorConfig,
    protocol::{ReceiverCapabilities, WorkerTelemetry},
};
use std::{
    collections::{BTreeMap, VecDeque},
    time::{Duration, Instant},
};

const TELEMETRY_FRESH_WINDOW: Duration = Duration::from_secs(10);
const EVICTION_RATE_WINDOW: Duration = Duration::from_secs(60);
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Clone, Debug)]
pub struct WorkerSnapshot {
    pub worker_url: String,
    pub pool: String,
    pub telemetry: WorkerTelemetry,
    pub capabilities: ReceiverCapabilities,
    pub updated_at: Instant,
    /// Rolling 60s `(sample_time, dram_eviction_bytes_delta, window_ms)` samples so
    /// discrete Mooncake 5% batch eviction bursts are smoothed into true physical `T_stay`.
    eviction_window: VecDeque<(Instant, u64, u64)>,
}

impl WorkerSnapshot {
    pub fn is_fresh(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.updated_at) <= TELEMETRY_FRESH_WINDOW
    }

    /// Estimated compute queue wait `T_queue(w)` in ms, combining Linker telemetry
    /// with Router-observed immediate in-flight request & prefill-token load so sudden
    /// long-context bursts are reflected immediately before the next heartbeat.
    pub fn est_queue_wait_ms(
        &self,
        router_inflight_reqs: usize,
        router_inflight_tokens: usize,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> f64 {
        let prefill_rate = self.effective_prefill_tok_per_sec(config, now).max(100.0);
        if self.is_fresh(now) && self.telemetry.t_queue_est_ms > 0.0 {
            let tele_reqs = self
                .telemetry
                .waiting_reqs
                .saturating_add(self.telemetry.running_reqs) as usize;
            let extra_router_reqs = router_inflight_reqs.saturating_sub(tele_reqs);
            // Weight extra sudden arrivals by observed per-request queue wait or token prefill time.
            let per_req_ms = if tele_reqs > 0 {
                (self.telemetry.t_queue_est_ms / tele_reqs as f64).clamp(500.0, 15_000.0)
            } else {
                2_000.0
            };
            let extra_tokens =
                router_inflight_tokens.saturating_sub(self.telemetry.waiting_tokens as usize);
            let token_delta_ms = if extra_router_reqs > 0 && extra_tokens > 0 {
                (extra_tokens as f64 / prefill_rate) * 1000.0
            } else {
                0.0
            };
            self.telemetry.t_queue_est_ms
                + (extra_router_reqs as f64 * per_req_ms).max(token_delta_ms)
        } else {
            let waiting = if self.is_fresh(now) {
                self.telemetry.waiting_reqs as usize
            } else {
                0
            };
            let effective_reqs = waiting.max(router_inflight_reqs.saturating_sub(1));
            let token_ms = if router_inflight_tokens > 0 {
                (router_inflight_tokens as f64 / prefill_rate) * 1000.0
            } else {
                0.0
            };
            (effective_reqs as f64 * 1_500.0).max(token_ms)
        }
    }

    /// Rolling 60s average DRAM eviction rate (bytes/s), smoothing discrete 5% Mooncake
    /// batch-eviction bursts while falling back cleanly to the single-frame rate on startup.
    pub fn rolling_eviction_rate_bps(&self, now: Instant) -> f64 {
        let mut total_bytes: u64 = 0;
        let mut total_window_ms: u64 = 0;
        for &(at, bytes, win_ms) in &self.eviction_window {
            if now.saturating_duration_since(at) <= EVICTION_RATE_WINDOW {
                total_bytes = total_bytes.saturating_add(bytes);
                total_window_ms = total_window_ms.saturating_add(win_ms);
            }
        }
        if total_window_ms >= 5_000 {
            if total_bytes > 0 {
                total_bytes as f64 / (total_window_ms as f64 / 1000.0)
            } else {
                0.0
            }
        } else {
            self.telemetry.dram_eviction_rate_bps
        }
    }

    /// Estimated L2 DRAM residency duration `T_stay(w)` in ms before eviction.
    pub fn est_dram_stay_ms(&self, config: &TokenOrchestratorConfig, now: Instant) -> f64 {
        if !self.is_fresh(now) {
            return 300_000.0;
        }
        let t = &self.telemetry;
        let evict_bps = self.rolling_eviction_rate_bps(now);
        if evict_bps > 1.0 && t.dram_capacity_bytes > 0 {
            // Active DRAM residency spans usable capacity (~85% watermark) divided by
            // smoothed long-run eviction bandwidth.
            let usable_bytes = (t.dram_capacity_bytes as f64) * 0.85;
            ((usable_bytes / evict_bps) * 1000.0).clamp(500.0, 600_000.0)
        } else if evict_bps > 1.0 {
            // Active evictions observed without capacity gauge -> assume short stay.
            15_000.0
        } else if t.dram_occupancy < config.l2_high_water {
            // Zero evictions observed across the rolling window while under high watermark.
            300_000.0
        } else {
            30_000.0
        }
    }

    /// Effective SSD/external load bandwidth (bytes/s) observed on this worker when SSD-bound.
    pub fn effective_ssd_bw_bps(&self, config: &TokenOrchestratorConfig, now: Instant) -> f64 {
        if self.is_fresh(now)
            && (self.telemetry.active_on_demand_reads > 0
                || self.telemetry.t_io_queue_ewma_ms >= 250.0)
            && self.telemetry.local_load_bw_bps.is_finite()
            && self.telemetry.local_load_bw_bps >= 100_000_000.0
        {
            // Bound measured bandwidth to physical SSD range (<= default_ssd_bw_bps) so
            // mixed DRAM+SSD load EWMAs cannot overstate pure SSD throughput.
            return self
                .telemetry
                .local_load_bw_bps
                .clamp(250_000_000.0, config.default_ssd_bw_bps);
        }
        config.default_ssd_bw_bps
    }

    pub fn effective_prefill_tok_per_sec(
        &self,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> f64 {
        if self.is_fresh(now) {
            if let Some(rate) = self.telemetry.prefill_tok_per_sec {
                if rate.is_finite() && rate > 100.0 {
                    return rate;
                }
            }
        }
        config.default_prefill_tok_per_sec
    }

    /// Effective L2 DRAM -> GPU bus bandwidth (bytes/s). Never allows slow L3 SSD
    /// `local_load_bw_bps` measurements to masquerade as DRAM transfer speed (which would
    /// cancel SSD-vs-DRAM savings in `dT_saved` and inflate `C_local_bw` by >10x).
    pub fn effective_local_bw_bps(&self, config: &TokenOrchestratorConfig, now: Instant) -> f64 {
        let dram_floor = (config.default_dram_bw_bps * 0.5).max(1e9);
        if self.is_fresh(now)
            && self.telemetry.local_load_bw_bps.is_finite()
            && self.telemetry.local_load_bw_bps >= dram_floor
        {
            return self.telemetry.local_load_bw_bps;
        }
        config.default_dram_bw_bps
    }
}

/// Derived cluster-wide resource pressure snapshot used by Planner and Feedback header.
#[derive(Clone, Debug, Default)]
pub struct ClusterPressure {
    pub l2_utilization: f64,
    pub l3_congestion: f64,
    pub l3_congestion_level: &'static str,
    pub global_io_queue_ms: f64,
    pub cluster_dram_capacity_bytes: u64,
    pub cluster_dram_used_bytes: u64,
    pub cluster_inflight_demand_bytes: u64,
    pub cluster_inflight_prefetch_bytes: u64,
    pub active_on_demand_reads: u64,
    pub recommended_dispatch: &'static str,
}

/// Shadow prices (expressed in milliseconds-equivalent) for admitting a segment transfer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowCosts {
    pub c_evict_ms: f64,
    pub c_local_bw_ms: f64,
    pub c_shared_io_ms: f64,
}

impl ShadowCosts {
    pub fn total_ms(self) -> f64 {
        self.c_evict_ms + self.c_local_bw_ms + self.c_shared_io_ms
    }
}

/// Mutable cluster telemetry and hot/evicted tracking owned by the orchestrator Actor
/// and published to lock-free readers on the HTTP hot path.
#[derive(Clone, Debug, Default)]
pub struct ClusterTelemetry {
    workers: BTreeMap<String, WorkerSnapshot>,
    /// Recently warm `group_id` or hot prefix tags in shared L2 DRAM -> last warm time.
    hot_prefixes: BTreeMap<String, Instant>,
    /// Bounded recent list of sessions evicted from L2 under pressure.
    evicted_sessions: VecDeque<String>,
    /// Whether RL end-of-step `suppress_l3_write` is active across the pool.
    pub suppress_l3_until: Option<Instant>,
    /// Cumulative counters exported via `/v1/kv/capabilities`.
    pub total_recompute_fallback_tokens: u64,
    pub total_suppressed_l3_write_bytes: u64,
    pub total_prefetch_submitted_bytes: u64,
    pub total_linker_ssd_stall_ms: u64,
}

impl ClusterTelemetry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update_worker(
        &mut self,
        worker_url: &str,
        pool: &str,
        telemetry: WorkerTelemetry,
        capabilities: Option<ReceiverCapabilities>,
        now: Instant,
    ) {
        self.total_recompute_fallback_tokens = self
            .total_recompute_fallback_tokens
            .saturating_add(telemetry.recompute_fallback_tokens_delta);
        self.total_suppressed_l3_write_bytes = self
            .total_suppressed_l3_write_bytes
            .saturating_add(telemetry.suppressed_l3_write_bytes_delta);
        self.total_prefetch_submitted_bytes = self
            .total_prefetch_submitted_bytes
            .saturating_add(telemetry.prefetch_submitted_bytes_delta);
        self.total_linker_ssd_stall_ms = self
            .total_linker_ssd_stall_ms
            .saturating_add(telemetry.linker_ssd_stall_ms_delta);

        let evict_delta = telemetry.dram_eviction_bytes_delta;
        let win_ms = telemetry.window_ms.max(1);
        let entry = self
            .workers
            .entry(worker_url.to_owned())
            .or_insert_with(|| WorkerSnapshot {
                worker_url: worker_url.to_owned(),
                pool: pool.to_owned(),
                telemetry: telemetry.clone(),
                capabilities: capabilities.clone().unwrap_or_default(),
                updated_at: now,
                eviction_window: VecDeque::with_capacity(128),
            });
        entry.pool = pool.to_owned();
        entry.telemetry = telemetry;
        if let Some(caps) = capabilities {
            entry.capabilities = caps;
        }
        entry.updated_at = now;
        entry.eviction_window.push_back((now, evict_delta, win_ms));
        while entry
            .eviction_window
            .front()
            .is_some_and(|&(at, _, _)| now.saturating_duration_since(at) > EVICTION_RATE_WINDOW)
        {
            entry.eviction_window.pop_front();
        }
        while entry.eviction_window.len() > 256 {
            entry.eviction_window.pop_front();
        }
    }

    pub fn worker(&self, worker_url: &str) -> Option<&WorkerSnapshot> {
        self.workers.get(worker_url)
    }

    pub fn mark_hot_prefix(&mut self, prefix_key: String, now: Instant, max_entries: usize) {
        if prefix_key.is_empty() {
            return;
        }
        self.hot_prefixes.insert(prefix_key, now);
        while self.hot_prefixes.len() > max_entries.saturating_mul(4).max(16) {
            if let Some(oldest) = self
                .hot_prefixes
                .iter()
                .min_by_key(|(_, at)| *at)
                .map(|(k, _)| k.clone())
            {
                self.hot_prefixes.remove(&oldest);
            } else {
                break;
            }
        }
    }

    pub fn remove_hot_prefix(&mut self, prefix_key: &str) {
        self.hot_prefixes.remove(prefix_key);
    }

    pub fn mark_session_evicted(&mut self, session_id: String, max_entries: usize) {
        if session_id.is_empty() || max_entries == 0 {
            return;
        }
        if self.evicted_sessions.iter().any(|s| s == &session_id) {
            return;
        }
        while self.evicted_sessions.len() >= max_entries {
            self.evicted_sessions.pop_front();
        }
        self.evicted_sessions.push_back(session_id);
    }

    pub fn clear_session_evicted(&mut self, session_id: &str) {
        self.evicted_sessions.retain(|s| s != session_id);
    }

    /// Reset hot prefixes and evicted lists (e.g. on RL `weight_update`).
    pub fn invalidate_all_cache_state(&mut self) {
        self.hot_prefixes.clear();
        self.evicted_sessions.clear();
        self.suppress_l3_until = None;
    }

    pub fn hot_prefixes_top_k(&self, now: Instant, limit: usize) -> Vec<String> {
        let mut live: Vec<(&String, &Instant)> = self
            .hot_prefixes
            .iter()
            .filter(|(_, at)| now.saturating_duration_since(**at) <= Duration::from_secs(120))
            .collect();
        live.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        live.into_iter()
            .take(limit)
            .map(|(k, _)| k.clone())
            .collect()
    }

    pub fn evicted_sessions_vec(&self, limit: usize) -> Vec<String> {
        self.evicted_sessions
            .iter()
            .rev()
            .take(limit)
            .cloned()
            .collect()
    }

    pub fn is_session_evicted(&self, session_id: &str) -> bool {
        self.evicted_sessions.iter().any(|s| s == session_id)
    }

    /// Aggregate fresh worker snapshots into cluster-wide L2/L3 pressure.
    pub fn pressure(&self, config: &TokenOrchestratorConfig, now: Instant) -> ClusterPressure {
        let mut count = 0usize;
        let mut l2_occ_sum = 0.0f64;
        let mut l2_occ_max = 0.0f64;
        let mut max_io_q_ms = 0.0f64;
        let mut dram_cap = 0u64;
        let mut dram_used = 0u64;
        let mut max_evict_bps = 0.0f64;
        let mut demand_bytes = 0u64;
        let mut prefetch_bytes = 0u64;
        let mut active_demand = 0u64;

        for w in self.workers.values().filter(|w| w.is_fresh(now)) {
            count += 1;
            let t = &w.telemetry;
            let mut occ = if t.dram_occupancy > 0.0 {
                t.dram_occupancy.clamp(0.0, 1.0)
            } else if t.dram_capacity_bytes > 0 {
                (t.dram_used_bytes as f64 / t.dram_capacity_bytes as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            // Defensive fallback: if active DRAM evictions are observed while capacity gauge
            // is unavailable/0, treat L2 occupancy as at least high-water so C_evict & gating fire.
            if occ == 0.0 && (t.dram_eviction_rate_bps > 1.0 || t.dram_eviction_bytes_delta > 0) {
                occ = config.l2_high_water.max(0.85);
            }
            max_evict_bps = max_evict_bps.max(t.dram_eviction_rate_bps);
            l2_occ_sum += occ;
            l2_occ_max = l2_occ_max.max(occ);
            let worker_io_q = t.t_io_queue_ewma_ms.max(t.t_io_queue_p95_ms * 0.5);
            max_io_q_ms = max_io_q_ms.max(worker_io_q);
            // Shared Mooncake Master reports the same pool capacity/used across workers:
            // use max rather than summing duplicate pool reports.
            dram_cap = dram_cap.max(t.dram_capacity_bytes);
            dram_used = dram_used.max(t.dram_used_bytes);
            demand_bytes = demand_bytes.saturating_add(t.inflight_load_bytes);
            prefetch_bytes = prefetch_bytes.saturating_add(t.inflight_prefetch_bytes);
            active_demand = active_demand.saturating_add(t.active_on_demand_reads);
        }

        let _ = max_evict_bps;

        let l2_utilization = if count > 0 {
            (0.5 * (l2_occ_sum / count as f64) + 0.5 * l2_occ_max).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let queue_ratio =
            (max_io_q_ms / config.l3_high_congestion_io_queue_ms.max(1.0)).clamp(0.0, 1.0);
        let demand_bonus = if active_demand > 0 {
            ((active_demand as f64) * 0.08).min(0.35)
        } else {
            0.0
        };
        let l3_congestion = (queue_ratio + demand_bonus * (1.0 - queue_ratio)).clamp(0.0, 1.0);
        let l3_congestion_level = if l3_congestion >= 0.70 {
            "high"
        } else if l3_congestion >= 0.30 {
            "moderate"
        } else {
            "low"
        };
        let recommended_dispatch = if l3_congestion >= 0.75 || l2_utilization >= 0.92 {
            "throttle"
        } else if l3_congestion >= 0.35 || l2_utilization >= config.l2_high_water {
            "hot_only"
        } else {
            "normal"
        };

        ClusterPressure {
            l2_utilization,
            l3_congestion,
            l3_congestion_level,
            global_io_queue_ms: max_io_q_ms,
            cluster_dram_capacity_bytes: dram_cap,
            cluster_dram_used_bytes: dram_used,
            cluster_inflight_demand_bytes: demand_bytes,
            cluster_inflight_prefetch_bytes: prefetch_bytes,
            active_on_demand_reads: active_demand,
            recommended_dispatch,
        }
    }

    /// Shared-pool L2 DRAM stay duration `T_stay` across workers sharing the same Mooncake pool.
    pub fn pool_dram_stay_ms(
        &self,
        worker_url: &str,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> f64 {
        let mut min_stay = self
            .worker(worker_url)
            .map(|w| w.est_dram_stay_ms(config, now))
            .unwrap_or(60_000.0);
        let pool = self.worker(worker_url).map(|w| w.pool.as_str());
        for w in self.workers.values().filter(|w| w.is_fresh(now)) {
            if pool.is_none_or(|p| p == w.pool) {
                min_stay = min_stay.min(w.est_dram_stay_ms(config, now));
            }
        }
        min_stay
    }

    /// Compute shadow resource costs `(C_evict, C_local_bw, C_shared_io)` in ms-equivalent
    /// for loading/prefetching a segment of `segment_bytes` into `worker_url`.
    pub fn shadow_costs(
        &self,
        worker_url: &str,
        segment_bytes: u64,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> ShadowCosts {
        let pressure = self.pressure(config, now);
        let worker = self.worker(worker_url);
        let seg_gib = (segment_bytes as f64) / GIB;

        // 1. C_evict: near zero while L2 has headroom (< l2_low_water), ramps quadratically
        // across `[l2_low_water, l2_high_water]` toward the true physical 1-for-1 FIFO victim
        // reload cost `victim_ssd_reload_ms` (amplified when active evictions are confirmed).
        let occ = worker
            .filter(|w| w.is_fresh(now))
            .map(|w| w.telemetry.dram_occupancy)
            .unwrap_or(0.0)
            .max(pressure.l2_utilization)
            .clamp(0.0, 1.0);
        let evict_pressure = if occ <= config.l2_low_water {
            0.05 * (occ / config.l2_low_water.max(0.01))
        } else {
            let span = (config.l2_high_water - config.l2_low_water).max(0.05);
            let norm = ((occ - config.l2_low_water) / span).clamp(0.0, 1.0);
            0.05 + 0.95 * norm * norm
        };
        let ssd_bw = worker
            .map(|w| w.effective_ssd_bw_bps(config, now))
            .unwrap_or(config.default_ssd_bw_bps)
            .max(1e6);
        let dram_bw = worker
            .map(|w| w.effective_local_bw_bps(config, now))
            .unwrap_or(config.default_dram_bw_bps)
            .max(1e6);
        let victim_ssd_reload_ms = (pressure.global_io_queue_ms
            + (segment_bytes as f64 / ssd_bw) * 1000.0
            - (segment_bytes as f64 / dram_bw) * 1000.0)
            .max(0.0);
        let active_evictions = self
            .workers
            .values()
            .filter(|w| w.is_fresh(now))
            .any(|w| w.rolling_eviction_rate_bps(now) > 1.0);
        let evict_activity_factor =
            if active_evictions && occ >= (config.l2_high_water - 0.06).max(config.l2_low_water) {
                1.20
            } else {
                1.0
            };
        let base_evict_unit_ms =
            (config.shadow_evict_weight_ms * seg_gib).max(victim_ssd_reload_ms);
        let c_evict_ms = base_evict_unit_ms * (evict_pressure * evict_activity_factor).min(1.15);

        // 2. C_local_bw: local PCIe/DRAM bus pressure scales with transfer duration & concurrent demand.
        let local_xfer_s = (segment_bytes as f64) / dram_bw;
        let local_demand = worker
            .filter(|w| w.is_fresh(now))
            .map(|w| w.telemetry.active_on_demand_reads)
            .unwrap_or(0);
        let c_local_bw_ms =
            config.shadow_local_bw_weight_ms * local_xfer_s * (1.0 + 0.75 * local_demand as f64);

        // 3. C_shared_io: shared L3 SSD contention across all workers in the pool.
        let ssd_xfer_s = (segment_bytes as f64) / ssd_bw;
        let c_shared_io_ms =
            config.shadow_shared_io_weight_ms * ssd_xfer_s * (0.2 + 3.0 * pressure.l3_congestion);

        ShadowCosts {
            c_evict_ms,
            c_local_bw_ms,
            c_shared_io_ms,
        }
    }

    /// Pick the least-loaded worker in `candidates` for issuing a `"shared_dram"` prefetch
    /// so we protect busy workers' local PCIe/DRAM bus.
    pub fn least_busy_prefetch_worker<'a>(
        &self,
        candidates: &'a [String],
        now: Instant,
    ) -> Option<&'a String> {
        candidates.iter().min_by_key(|url| {
            self.worker(url)
                .filter(|w| w.is_fresh(now))
                .map(|w| {
                    (
                        w.telemetry.active_on_demand_reads,
                        w.telemetry.inflight_prefetch_ops,
                        w.telemetry.inflight_prefetch_bytes,
                        w.telemetry.waiting_reqs,
                    )
                })
                .unwrap_or((0, 0, 0, 0))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_costs_rise_sharply_under_l2_and_l3_pressure() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let mut tele = ClusterTelemetry::new();

        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.25,
                t_io_queue_ewma_ms: 50.0,
                active_on_demand_reads: 0,
                ..Default::default()
            },
            None,
            now,
        );
        let low = tele.shadow_costs("http://w0:30000", 4 * (1 << 30), &cfg, now);

        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.95,
                t_io_queue_ewma_ms: 9_000.0,
                active_on_demand_reads: 4,
                ..Default::default()
            },
            None,
            now,
        );
        let high = tele.shadow_costs("http://w0:30000", 4 * (1 << 30), &cfg, now);
        assert!(high.c_evict_ms > low.c_evict_ms * 10.0);
        assert!(high.c_shared_io_ms > low.c_shared_io_ms * 5.0);
        assert!(high.c_local_bw_ms > low.c_local_bw_ms * 2.0);
    }

    #[test]
    fn pressure_aggregates_l3_congestion_and_recommended_dispatch() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let mut tele = ClusterTelemetry::new();
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.93,
                t_io_queue_ewma_ms: 10_000.0,
                active_on_demand_reads: 2,
                ..Default::default()
            },
            None,
            now,
        );
        let p = tele.pressure(&cfg, now);
        assert!(p.l3_congestion >= 0.9);
        assert_eq!(p.l3_congestion_level, "high");
        assert_eq!(p.recommended_dispatch, "throttle");
    }

    #[test]
    fn eviction_fallback_sets_l2_utilization_when_capacity_missing() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let mut tele = ClusterTelemetry::new();
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.0,
                dram_used_bytes: 0,
                dram_capacity_bytes: 0,
                dram_eviction_rate_bps: 200_000_000.0,
                ..Default::default()
            },
            None,
            now,
        );
        let p = tele.pressure(&cfg, now);
        assert!(p.l2_utilization >= cfg.l2_high_water);
        assert_eq!(p.recommended_dispatch, "hot_only");
    }

    #[test]
    fn rolling_eviction_window_smooths_batch_bursts_into_true_dram_stay_time() {
        let cfg = TokenOrchestratorConfig::default();
        let start = Instant::now();
        let mut tele = ClusterTelemetry::new();
        let cap = 192 * (1u64 << 30); // 192 GiB cluster DRAM

        // Simulate 30s of 500ms telemetry ticks with ONE discrete 9.6 GiB Mooncake batch eviction
        // burst (instantaneous 0.5s rate = 19.2 GiB/s, true 30s rate = 0.32 GiB/s -> T_stay ~ 510s).
        for i in 0..60u64 {
            let at = start + Duration::from_millis(i * 500);
            let burst = i == 30;
            tele.update_worker(
                "http://w0:30000",
                "pool",
                WorkerTelemetry {
                    window_ms: 500,
                    dram_occupancy: 0.83,
                    dram_capacity_bytes: cap,
                    dram_eviction_bytes_delta: if burst { 9_600_000_000 } else { 0 },
                    dram_eviction_rate_bps: if burst { 19_200_000_000.0 } else { 0.0 },
                    ..Default::default()
                },
                None,
                at,
            );
        }
        let end = start + Duration::from_millis(59 * 500);
        let stay_ms = tele.pool_dram_stay_ms("http://w0:30000", &cfg, end);
        assert!(
            stay_ms > 400_000.0 && stay_ms <= 600_000.0,
            "smoothed T_stay should reflect ~0.32 GB/s (~540s), got {stay_ms}ms"
        );
    }
}
