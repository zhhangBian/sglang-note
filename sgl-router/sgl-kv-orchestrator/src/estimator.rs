// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Conditioned rolling tool-wait estimator (`T_tool_rem(tau)` and confidence `p(tau)`)
//! with shared RL Rollout group distributions (`p -> 1`) and gated ideal-timing reference.

use std::collections::{BTreeMap, VecDeque};

/// Output of querying the future return-time estimator for a waiting session.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaitEstimate {
    /// Whether the session is expected to return (false for known terminal turn or extreme tail).
    pub will_return: bool,
    /// Estimated remaining external tool wait time `T_tool_rem(tau)` in milliseconds.
    pub remaining_ms: f64,
    /// Confidence `p(tau) in [0.0, 1.0]`: low when samples are sparse or high-variance,
    /// high when survivors are concentrated or structured RL Rollout group info is known.
    pub confidence: f64,
    /// Number of surviving historical samples strictly exceeding elapsed wait `tau`.
    pub survivor_samples: usize,
    /// Source tier that produced this estimate (for metrics/debugging).
    pub source: EstimateSource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EstimateSource {
    IdealTiming,
    RlGroup,
    ToolClass,
    Session,
    Global,
    PriorFallback,
}

/// Optional context for an estimation query.
#[derive(Clone, Debug, Default)]
pub struct EstimateQuery<'a> {
    pub session_id: &'a str,
    pub tool_name: Option<&'a str>,
    pub group_id: Option<&'a str>,
    /// Elapsed milliseconds since the previous turn finished (`tau`).
    pub elapsed_ms: f64,
    /// Remaining active sibling trajectories in an RL Rollout prompt group, if known.
    pub rl_group_remaining: Option<u32>,
    /// Optional ideal-timing reference wait (seconds), honored ONLY when `allow_ideal_timing`.
    pub ideal_tool_wait_s: Option<f64>,
    /// Optional ideal-timing terminal turn flag, honored ONLY when `allow_ideal_timing`.
    pub ideal_is_final_turn: Option<bool>,
}

/// Bounded ring buffer of observed inter-turn wait durations (ms) plus terminal-turn count.
#[derive(Clone, Debug)]
struct SampleBucket {
    /// Observed non-terminal inter-turn gaps in milliseconds.
    waits_ms: VecDeque<f64>,
    /// Observed terminal turns (session ended without returning) in rolling window.
    terminal_count: u64,
    /// Total non-terminal returns observed in rolling window.
    return_count: u64,
    capacity: usize,
}

impl SampleBucket {
    fn new(capacity: usize) -> Self {
        Self {
            waits_ms: VecDeque::with_capacity(capacity.min(256)),
            terminal_count: 0,
            return_count: 0,
            capacity: capacity.max(8),
        }
    }

    fn record_wait(&mut self, wait_ms: f64) {
        if !wait_ms.is_finite() || wait_ms < 0.0 {
            return;
        }
        if self.waits_ms.len() >= self.capacity {
            self.waits_ms.pop_front();
        }
        self.waits_ms.push_back(wait_ms);
        self.return_count = self.return_count.saturating_add(1);
    }

    fn record_terminal(&mut self) {
        self.terminal_count = self.terminal_count.saturating_add(1);
        // Periodically decay counters to keep non-stationary distributions adaptive.
        if self.return_count + self.terminal_count > (self.capacity as u64) * 4 {
            self.return_count /= 2;
            self.terminal_count /= 2;
        }
    }

    /// Conditioned empirical remaining wait given elapsed time `tau_ms`.
    /// Drops historical samples `<= tau_ms`, computes median + IQR over survivors,
    /// and scales confidence by sample support, inverse dispersion, and return rate.
    fn query_conditioned(&self, tau_ms: f64, source: EstimateSource) -> Option<WaitEstimate> {
        let mut survivors: Vec<f64> = self
            .waits_ms
            .iter()
            .copied()
            .filter(|&w| w > tau_ms)
            .map(|w| w - tau_ms)
            .collect();
        if survivors.is_empty() {
            return None;
        }
        survivors.sort_by(|a, b| a.total_cmp(b));
        let n = survivors.len();
        let median = percentile_sorted(&survivors, 0.50);
        let p25 = percentile_sorted(&survivors, 0.25);
        let p75 = percentile_sorted(&survivors, 0.75);
        let iqr = (p75 - p25).max(0.0);

        // Tighter conditional remaining distribution => higher confidence.
        let dispersion_ratio = iqr / median.max(100.0);
        let c_disp = 1.0 / (1.0 + dispersion_ratio);
        // Support grows smoothly with survivor count; avoids overconfidence on 1-2 samples.
        let c_support = (n as f64) / ((n as f64) + 4.0);
        // Survival-adjusted continuation probability accounting for terminal turns.
        let total_turns = (self.return_count + self.terminal_count).max(1) as f64;
        let base_return_prob = (self.return_count as f64 / total_turns).clamp(0.1, 1.0);
        let survival_share = (n as f64) / (self.waits_ms.len().max(1) as f64);
        let c_return = (base_return_prob * (0.4 + 0.6 * survival_share)).clamp(0.1, 1.0);

        let confidence = (c_disp * c_support * c_return).clamp(0.05, 0.95);
        Some(WaitEstimate {
            will_return: true,
            remaining_ms: median,
            confidence,
            survivor_samples: n,
            source,
        })
    }
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Hierarchical rolling tool-wait estimator.
///
/// Lookup priority:
/// 1. Gated Ideal-Timing reference (ONLY when `allow_ideal_timing == true` for ablations).
/// 2. RL Rollout `group_id` bucket (sibling trajectories share repo/test latency distribution;
///    confidence boosted toward 1.0 when sibling trajectories remain active).
/// 3. Tool category (`tool_name`) bucket.
/// 4. Per-session bucket.
/// 5. Global cluster inter-turn bucket.
/// 6. Conservative low-confidence prior fallback when cold-starting.
pub struct ToolWaitEstimator {
    window_size: usize,
    max_keys: usize,
    allow_ideal_timing: bool,
    by_group: BTreeMap<String, SampleBucket>,
    by_tool: BTreeMap<String, SampleBucket>,
    by_session: BTreeMap<String, SampleBucket>,
    global: SampleBucket,
}

impl ToolWaitEstimator {
    pub fn new(window_size: usize, allow_ideal_timing: bool) -> Self {
        Self {
            window_size: window_size.max(8),
            max_keys: 512,
            allow_ideal_timing,
            by_group: BTreeMap::new(),
            by_tool: BTreeMap::new(),
            by_session: BTreeMap::new(),
            global: SampleBucket::new(window_size.max(8)),
        }
    }

    pub fn allow_ideal_timing(&self) -> bool {
        self.allow_ideal_timing
    }

    fn touch_bucket<'a>(
        map: &'a mut BTreeMap<String, SampleBucket>,
        key: &str,
        window_size: usize,
        max_keys: usize,
    ) -> &'a mut SampleBucket {
        if !map.contains_key(key) && map.len() >= max_keys {
            if let Some(first_key) = map.keys().next().cloned() {
                map.remove(&first_key);
            }
        }
        map.entry(key.to_owned())
            .or_insert_with(|| SampleBucket::new(window_size))
    }

    /// Record an observed inter-turn tool wait duration (ms) upon next turn arrival.
    pub fn observe_wait(
        &mut self,
        session_id: &str,
        tool_name: Option<&str>,
        group_id: Option<&str>,
        wait_ms: f64,
    ) {
        if !wait_ms.is_finite() || wait_ms < 0.0 {
            return;
        }
        self.global.record_wait(wait_ms);
        Self::touch_bucket(
            &mut self.by_session,
            session_id,
            self.window_size,
            self.max_keys,
        )
        .record_wait(wait_ms);
        if let Some(tool) = tool_name.filter(|s| !s.is_empty()) {
            Self::touch_bucket(&mut self.by_tool, tool, self.window_size, self.max_keys)
                .record_wait(wait_ms);
        }
        if let Some(group) = group_id.filter(|s| !s.is_empty()) {
            Self::touch_bucket(&mut self.by_group, group, self.window_size, self.max_keys)
                .record_wait(wait_ms);
        }
    }

    /// Record a terminal turn (session finished or early-stopped) to calibrate return rates.
    pub fn observe_terminal(
        &mut self,
        session_id: &str,
        tool_name: Option<&str>,
        group_id: Option<&str>,
    ) {
        self.global.record_terminal();
        if let Some(b) = self.by_session.get_mut(session_id) {
            b.record_terminal();
        }
        if let Some(tool) = tool_name.and_then(|t| self.by_tool.get_mut(t)) {
            tool.record_terminal();
        }
        if let Some(group) = group_id.and_then(|g| self.by_group.get_mut(g)) {
            group.record_terminal();
        }
    }

    /// Clear per-step group statistics (e.g. on RL `weight_update` step boundary).
    pub fn reset_groups(&mut self) {
        self.by_group.clear();
    }

    /// Query `T_tool_rem(tau)` and `p(tau)` conditioned on elapsed time `query.elapsed_ms`.
    pub fn estimate(&self, query: &EstimateQuery<'_>) -> WaitEstimate {
        let tau = query.elapsed_ms.max(0.0);

        // 1. Ideal-timing reference mode (strictly gated off by default).
        if self.allow_ideal_timing {
            if query.ideal_is_final_turn == Some(true) {
                return WaitEstimate {
                    will_return: false,
                    remaining_ms: 0.0,
                    confidence: 1.0,
                    survivor_samples: 1,
                    source: EstimateSource::IdealTiming,
                };
            }
            if let Some(wait_s) = query.ideal_tool_wait_s {
                if wait_s.is_finite() && wait_s >= 0.0 {
                    return WaitEstimate {
                        will_return: true,
                        remaining_ms: (wait_s * 1000.0 - tau).max(0.0),
                        confidence: 1.0,
                        survivor_samples: 1,
                        source: EstimateSource::IdealTiming,
                    };
                }
            }
        }

        // 2. RL Rollout prompt-group shared distribution (high-confidence p -> 1).
        if let Some(group_id) = query.group_id.filter(|s| !s.is_empty()) {
            if let Some(mut est) = self
                .by_group
                .get(group_id)
                .and_then(|b| b.query_conditioned(tau, EstimateSource::RlGroup))
            {
                // Even 1-2 completed sibling trajectories in the same RL repo/test group
                // strongly predict remaining trajectories in that group.
                if query.rl_group_remaining.unwrap_or(0) > 0 {
                    est.confidence = est.confidence.clamp(0.88, 0.98);
                } else {
                    est.confidence = (est.confidence * 1.25).min(0.95);
                }
                return est;
            }
        }

        // 3. Tool-category empirical survival distribution (prefer >= 3 survivors, else fall back).
        let tool_est = query
            .tool_name
            .filter(|s| !s.is_empty())
            .and_then(|t| self.by_tool.get(t))
            .and_then(|b| b.query_conditioned(tau, EstimateSource::ToolClass));
        if let Some(est) = tool_est.filter(|e| e.survivor_samples >= 3) {
            return self.apply_rl_boost(est, query);
        }

        // 4. Session-specific distribution.
        let session_est = self
            .by_session
            .get(query.session_id)
            .and_then(|b| b.query_conditioned(tau, EstimateSource::Session));
        if let Some(est) = session_est.filter(|e| e.survivor_samples >= 3) {
            return self.apply_rl_boost(est, query);
        }

        // 5. Global cluster inter-turn distribution (or sparse tool/session estimate).
        if let Some(est) = self.global.query_conditioned(tau, EstimateSource::Global) {
            return self.apply_rl_boost(est, query);
        }
        if let Some(est) = tool_est.or(session_est) {
            return self.apply_rl_boost(est, query);
        }

        // 6. Cold-start / beyond-max-observed-wait conservative prior.
        // If elapsed time already exceeds every observed wait in a populated bucket,
        // confidence decays conservatively so we avoid blind prefetching on stalled sessions.
        let had_samples = !self.global.waits_ms.is_empty();
        let mut fallback = WaitEstimate {
            will_return: true,
            remaining_ms: if had_samples { 5_000.0 } else { 2_500.0 },
            confidence: if had_samples { 0.10 } else { 0.15 },
            survivor_samples: 0,
            source: EstimateSource::PriorFallback,
        };
        if query.group_id.is_some() && query.rl_group_remaining.unwrap_or(0) > 0 {
            // Known structured RL rollout group with pending trajectories still has high
            // confidence that the shared prompt prefix will be consumed.
            fallback.confidence = 0.80;
        }
        fallback
    }

    fn apply_rl_boost(&self, mut est: WaitEstimate, query: &EstimateQuery<'_>) -> WaitEstimate {
        if query.group_id.is_some() && query.rl_group_remaining.unwrap_or(0) > 0 {
            est.confidence = est.confidence.clamp(0.85, 0.98);
        }
        est
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditioned_estimator_filters_fast_failures_after_elapsed_tau() {
        let mut est = ToolWaitEstimator::new(64, false);
        // Bimodal test command: half fail fast (~400ms), half run full suite (~20,000ms).
        for _ in 0..10 {
            est.observe_wait("s1", Some("pytest"), None, 400.0);
        }
        for _ in 0..10 {
            est.observe_wait("s1", Some("pytest"), None, 20_000.0);
        }
        // At tau=0ms, distribution is bimodal (wide IQR) => lower confidence.
        let at_0 = est.estimate(&EstimateQuery {
            session_id: "s1",
            tool_name: Some("pytest"),
            elapsed_ms: 0.0,
            ..Default::default()
        });
        // At tau=1500ms, fast failures (400ms) are eliminated => remaining ~18.5s with high confidence!
        let at_1500 = est.estimate(&EstimateQuery {
            session_id: "s1",
            tool_name: Some("pytest"),
            elapsed_ms: 1_500.0,
            ..Default::default()
        });
        assert!(at_1500.remaining_ms > 17_000.0 && at_1500.remaining_ms < 19_500.0);
        assert!(at_1500.confidence > at_0.confidence);
        assert_eq!(at_1500.survivor_samples, 10);
        assert_eq!(at_1500.source, EstimateSource::ToolClass);
    }

    #[test]
    fn rl_group_shares_sibling_wait_distribution_with_high_confidence() {
        let mut est = ToolWaitEstimator::new(64, false);
        est.observe_wait("traj-1", Some("bash"), Some("step0-grpA"), 6_200.0);
        est.observe_wait("traj-2", Some("bash"), Some("step0-grpA"), 6_400.0);
        let q = est.estimate(&EstimateQuery {
            session_id: "traj-3",
            tool_name: Some("bash"),
            group_id: Some("step0-grpA"),
            elapsed_ms: 1_000.0,
            rl_group_remaining: Some(5),
            ..Default::default()
        });
        assert_eq!(q.source, EstimateSource::RlGroup);
        assert!(q.confidence >= 0.88);
        assert!((q.remaining_ms - 5_300.0).abs() < 250.0);
    }

    #[test]
    fn ideal_timing_is_strictly_ignored_unless_explicitly_enabled() {
        let disabled = ToolWaitEstimator::new(64, false);
        let q = EstimateQuery {
            session_id: "s",
            ideal_tool_wait_s: Some(12.0),
            ideal_is_final_turn: Some(false),
            ..Default::default()
        };
        let res_off = disabled.estimate(&q);
        assert_ne!(res_off.source, EstimateSource::IdealTiming);
        assert!(res_off.confidence < 0.5);

        let enabled = ToolWaitEstimator::new(64, true);
        let res_on = enabled.estimate(&q);
        assert_eq!(res_on.source, EstimateSource::IdealTiming);
        assert_eq!(res_on.confidence, 1.0);
        assert!((res_on.remaining_ms - 12_000.0).abs() < 1e-6);

        let res_final = enabled.estimate(&EstimateQuery {
            session_id: "s",
            ideal_is_final_turn: Some(true),
            ..Default::default()
        });
        assert!(!res_final.will_return);
    }
}
