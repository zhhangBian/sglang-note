// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Bidirectional `Router -> Harness` lightweight feedback header & JSON snapshot.
//!
//! Piggybacks compact cluster L2/L3 pressure and hot-prefix state onto normal
//! inference HTTP response headers (`x-kv-orchestrator-feedback`) with zero extra
//! polling and O(1) cached header cloning on the hot path. Unmodified clients safely
//! ignore the header.

use crate::{config::TokenOrchestratorConfig, telemetry::ClusterTelemetry};
use http::HeaderValue;
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub const FEEDBACK_HEADER_NAME: &str = "x-kv-orchestrator-feedback";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionAdvice {
    pub tier: String,
    pub suggest_compact: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefetch_status: Option<String>,
}

/// Compact cluster feedback payload serialized into `x-kv-orchestrator-feedback`
/// and returned by `GET /v1/kv/cluster_feedback`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterFeedback {
    pub hot_prefixes: Vec<String>,
    pub l2_utilization: f64,
    /// Normalized L3 congestion score in `[0.0, 1.0]` for numeric consumers.
    pub l3_congestion: f64,
    /// Categorical L3 congestion level (`"low" | "moderate" | "high"`).
    pub l3_congestion_level: String,
    pub t_io_queue_s: f64,
    pub evicted_sessions: Vec<String>,
    /// Dispatch advice: `"normal" | "hot_only" | "throttle"`.
    pub recommended_dispatch: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_advice: Option<SessionAdvice>,
}

/// Cached, lock-free-friendly snapshot shared between the orchestrator Actor
/// and HTTP request handlers.
#[derive(Clone, Debug)]
pub struct FeedbackSnapshot {
    pub feedback: ClusterFeedback,
    pub base_header: Option<HeaderValue>,
}

impl FeedbackSnapshot {
    pub fn build(
        telemetry: &ClusterTelemetry,
        config: &TokenOrchestratorConfig,
        now: Instant,
    ) -> Self {
        let p = telemetry.pressure(config, now);
        let feedback = ClusterFeedback {
            hot_prefixes: telemetry.hot_prefixes_top_k(now, config.max_hot_prefixes),
            l2_utilization: round3(p.l2_utilization),
            l3_congestion: round3(p.l3_congestion),
            l3_congestion_level: p.l3_congestion_level.to_owned(),
            t_io_queue_s: round3(p.global_io_queue_ms / 1000.0),
            evicted_sessions: telemetry.evicted_sessions_vec(config.max_evicted_sessions),
            recommended_dispatch: p.recommended_dispatch.to_owned(),
            session_advice: None,
        };
        let base_header = serde_json::to_string(&feedback)
            .ok()
            .and_then(|json| HeaderValue::from_str(&json).ok());
        Self {
            feedback,
            base_header,
        }
    }

    /// Return the pre-serialized base `HeaderValue` in O(1) unless this session has
    /// specific eviction/compaction advice to attach.
    pub fn header_for_session(
        &self,
        session_id: Option<&str>,
        session_prefetch_status: Option<&str>,
    ) -> Option<HeaderValue> {
        let Some(sid) = session_id else {
            return self.base_header.clone();
        };
        let is_evicted = self.feedback.evicted_sessions.iter().any(|s| s == sid);
        let suggest_compact = is_evicted && self.feedback.l3_congestion >= 0.50;
        if !is_evicted && session_prefetch_status.is_none() {
            return self.base_header.clone();
        }
        let mut custom = self.feedback.clone();
        custom.session_advice = Some(SessionAdvice {
            tier: if is_evicted {
                "l3_evicted".into()
            } else {
                "l2".into()
            },
            suggest_compact,
            prefetch_status: session_prefetch_status.map(str::to_owned),
        });
        serde_json::to_string(&custom)
            .ok()
            .and_then(|json| HeaderValue::from_str(&json).ok())
            .or_else(|| self.base_header.clone())
    }
}

fn round3(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::WorkerTelemetry;

    #[test]
    fn feedback_header_roundtrips_and_attaches_compaction_advice_when_evicted() {
        let cfg = TokenOrchestratorConfig::default();
        let now = Instant::now();
        let mut tele = ClusterTelemetry::new();
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.85,
                t_io_queue_ewma_ms: 4_500.0,
                ..Default::default()
            },
            None,
            now,
        );
        tele.mark_hot_prefix("step0-grp1".into(), now, 8);
        tele.mark_session_evicted("sess-long".into(), 8);

        let snap = FeedbackSnapshot::build(&tele, &cfg, now);
        let base = snap.header_for_session(Some("sess-other"), None).unwrap();
        let parsed: ClusterFeedback = serde_json::from_str(base.to_str().unwrap()).unwrap();
        assert_eq!(parsed.hot_prefixes, vec!["step0-grp1"]);
        assert!(parsed.l3_congestion >= 0.5 && parsed.l3_congestion < 0.75);
        assert_eq!(parsed.recommended_dispatch, "hot_only");
        assert!(parsed.session_advice.is_none());

        let advised = snap
            .header_for_session(Some("sess-long"), Some("canceled_congested"))
            .unwrap();
        let parsed_adv: ClusterFeedback = serde_json::from_str(advised.to_str().unwrap()).unwrap();
        let advice = parsed_adv.session_advice.unwrap();
        assert_eq!(advice.tier, "l3_evicted");
        assert!(advice.suggest_compact);
        assert_eq!(
            advice.prefetch_status.as_deref(),
            Some("canceled_congested")
        );

        // Severe L3 congestion escalates dispatch recommendation to "throttle".
        tele.update_worker(
            "http://w0:30000",
            "pool",
            WorkerTelemetry {
                dram_occupancy: 0.85,
                t_io_queue_ewma_ms: 7_000.0,
                ..Default::default()
            },
            None,
            now,
        );
        let severe = FeedbackSnapshot::build(&tele, &cfg, now);
        assert_eq!(severe.feedback.recommended_dispatch, "throttle");
    }
}
