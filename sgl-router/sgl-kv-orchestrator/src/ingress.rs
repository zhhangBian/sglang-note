// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Bounded ingress for Router lifecycle requests, passive routing observations,
//! lock-free joint routing recommendations, and piggybacked Harness feedback.

use crate::{
    dispatch_gate::{DispatchGate, DispatchPermit, DispatchRequest, LookaheadHook},
    feedback::{ClusterFeedback, FeedbackSnapshot},
    models::SessionIdentity,
    planner::{recommend_joint_worker, JointRoutingDecision, RoutingCandidate},
    protocol::MAX_SCOPE_TOKENS,
    runtime::Actor,
    session_index::{IndexError, RequestIdentity},
    telemetry::ClusterTelemetry,
    OrchestrationConfig,
};
use bytes::Bytes;
use http::{HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, RwLock,
    },
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot};

/// Router admission errors. The text is diagnostic and never selects the wire code.
#[derive(Debug, Serialize)]
#[serde(tag = "code", content = "reason", rename_all = "snake_case")]
pub enum ControlError {
    InvalidPayload(String),
    Capacity(String),
    Conflict(String),
    Rejected(String),
    #[serde(rename = "unknown")]
    Unavailable(&'static str),
}

impl From<IndexError> for ControlError {
    fn from(error: IndexError) -> Self {
        match error {
            IndexError::Capacity(_) => Self::Capacity(error.to_string()),
            IndexError::Conflict => Self::Conflict(error.to_string()),
            _ => Self::Rejected(error.to_string()),
        }
    }
}

impl From<&str> for ControlError {
    fn from(reason: &str) -> Self {
        Self::Rejected(reason.into())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KvContext {
    pub session_id: String,
    pub incarnation: String,
    pub branch_id: String,
    pub revision: u64,
    pub branch_revision: u64,
    pub request_id: String,
    pub request_incarnation: String,
    // TokenOrchestrator optional additive Harness metadata (all default to None).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rl_step: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction_watermark_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork_parent_session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_group_trajectories: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_update_imminent: Option<bool>,
    /// Ideal-timing reference fields (strictly ignored unless `allow_ideal_timing: true`).
    #[serde(
        default,
        alias = "oracle_tool_wait_s",
        skip_serializing_if = "Option::is_none"
    )]
    pub ideal_tool_wait_s: Option<f64>,
    #[serde(
        default,
        alias = "oracle_is_final_turn",
        skip_serializing_if = "Option::is_none"
    )]
    pub ideal_is_final_turn: Option<bool>,
}

impl KvContext {
    pub(crate) fn task(&self, caller: &str) -> SessionIdentity {
        SessionIdentity {
            caller_id: caller.into(),
            session_id: self.session_id.clone(),
            incarnation: self.incarnation.clone(),
        }
    }

    pub(crate) fn request(&self) -> RequestIdentity {
        RequestIdentity {
            request_id: self.request_id.clone(),
            incarnation: self.request_incarnation.clone(),
        }
    }
}

pub(crate) enum Message {
    Api(Value, oneshot::Sender<Result<Value, ControlError>>),
    Routed(Box<Route>),
    TurnFinished(TurnCompletion),
    LookaheadPrefetch(String),
}

pub(crate) struct Route {
    pub context: KvContext,
    pub tokens: Vec<u32>,
    pub original_end: usize,
    pub salt: Option<String>,
    pub worker: String,
    pub observed_at: Instant,
    pub prefetch_end: Option<usize>,
}

pub(crate) struct TurnCompletion {
    pub session_id: String,
    pub worker: String,
    pub tool_name: Option<String>,
    pub group_id: Option<String>,
    pub finished_at: Instant,
}

/// Lock-free-friendly snapshot updated by the single Actor and read synchronously
/// on the HTTP hot path (zero Actor round-trip).
pub(crate) struct SharedRuntimeView {
    pub feedback: FeedbackSnapshot,
    pub telemetry: ClusterTelemetry,
    pub session_last_worker: BTreeMap<String, (String, Instant)>,
    pub group_workers: BTreeMap<String, BTreeSet<String>>,
    pub warm_dram_keys: BTreeMap<String, Instant>,
    pub session_prefetch_status: BTreeMap<String, String>,
}

impl SharedRuntimeView {
    pub fn new(config: &OrchestrationConfig) -> Self {
        let telemetry = ClusterTelemetry::new();
        let feedback =
            FeedbackSnapshot::build(&telemetry, &config.token_orchestrator, Instant::now());
        Self {
            feedback,
            telemetry,
            session_last_worker: BTreeMap::new(),
            group_workers: BTreeMap::new(),
            warm_dram_keys: BTreeMap::new(),
            session_prefetch_status: BTreeMap::new(),
        }
    }
}

/// Bounded admission handle. Queue pressure drops optional route observations;
/// inference retains its ordinary path.
pub struct Runtime {
    tx: mpsc::Sender<Message>,
    dropped_routes: Arc<AtomicU64>,
    config: OrchestrationConfig,
    shared: Arc<RwLock<SharedRuntimeView>>,
    gate: Arc<DispatchGate>,
}

impl Runtime {
    pub async fn start(
        config: OrchestrationConfig,
        workers: impl Fn() -> Vec<String> + Send + 'static,
    ) -> anyhow::Result<Arc<Self>> {
        config.validate()?;
        let (tx, rx) = mpsc::channel(config.queue_capacity);
        let dropped_routes = Arc::new(AtomicU64::new(0));
        let shared = Arc::new(RwLock::new(SharedRuntimeView::new(&config)));
        let telemetry_view = Arc::new(RwLock::new(ClusterTelemetry::new()));
        let tx_lookahead = tx.clone();
        let lookahead_hook: LookaheadHook = Arc::new(move |sid: String| {
            let _ = tx_lookahead.try_send(Message::LookaheadPrefetch(sid));
        });
        let gate = Arc::new(DispatchGate::new(
            config.token_orchestrator.clone(),
            Arc::clone(&telemetry_view),
            Some(lookahead_hook),
        ));
        let actor = Actor::new(
            config.clone(),
            Box::new(workers),
            dropped_routes.clone(),
            shared.clone(),
            Arc::clone(&gate),
            telemetry_view,
        )
        .await?;
        let runtime = Arc::new(Self {
            tx,
            dropped_routes,
            config,
            shared,
            gate,
        });
        tokio::spawn(actor.run(rx));
        Ok(runtime)
    }

    pub fn token_orchestrator_enabled(&self) -> bool {
        self.config.token_orchestrator.enabled
    }

    pub fn joint_routing_enabled(&self) -> bool {
        self.config.token_orchestrator.enabled
            && self.config.token_orchestrator.joint_routing_enabled
    }

    pub fn dispatch_gate_enabled(&self) -> bool {
        self.config.token_orchestrator.enabled
            && self.config.token_orchestrator.joint_routing_enabled
            && self.config.token_orchestrator.dispatch_gate_enabled
    }

    pub fn is_shared_dram_warm(&self, session_id: Option<&str>, group_id: Option<&str>) -> bool {
        let now = Instant::now();
        let warm_window = Duration::from_secs(90);
        let Ok(guard) = self.shared.read() else {
            return false;
        };
        session_id
            .and_then(|sid| guard.warm_dram_keys.get(sid))
            .is_some_and(|at| now.saturating_duration_since(*at) <= warm_window)
            || group_id
                .and_then(|gid| guard.warm_dram_keys.get(gid))
                .is_some_and(|at| now.saturating_duration_since(*at) <= warm_window)
    }

    /// Acquire a Router-side Working-Set Cohort execution permit and selected worker.
    pub async fn acquire_dispatch_permit(&self, req: DispatchRequest) -> Option<DispatchPermit> {
        if !self.dispatch_gate_enabled() {
            return None;
        }
        self.gate.acquire(req).await
    }

    pub fn bidirectional_feedback_enabled(&self) -> bool {
        self.config.token_orchestrator.enabled
            && self
                .config
                .token_orchestrator
                .bidirectional_feedback_enabled
    }

    pub fn authorized(&self, headers: &HeaderMap) -> bool {
        self.bearer_matches(headers.get("authorization"))
    }

    pub fn request_prefetch_authorized(&self, headers: &HeaderMap) -> bool {
        // This header is local to the Router and outside the proxy's forwarding
        // whitelist. Inference can keep its own Authorization header.
        self.bearer_matches(headers.get("x-kv-control-authorization"))
    }

    fn bearer_matches(&self, header: Option<&HeaderValue>) -> bool {
        header
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.strip_prefix("Bearer ") == Some(self.config.control_bearer.as_str()))
    }

    /// Synchronous, lock-minimal joint routing recommendation (`min_w(T_queue(w) + T_load(s,w))`).
    /// `candidates` carries `(worker_url, router_inflight_reqs, router_inflight_prefill_tokens)`.
    /// Never awaits the Actor or blocks on network I/O.
    pub fn recommend_worker(
        &self,
        candidates: &[(String, usize, usize)],
        baseline_worker: &str,
        session_id: Option<&str>,
        group_id: Option<&str>,
        input_tokens: u64,
    ) -> Option<JointRoutingDecision> {
        if !self.joint_routing_enabled() || candidates.len() <= 1 {
            return None;
        }
        let now = Instant::now();
        let guard = self.shared.read().ok()?;
        let prev = session_id.and_then(|sid| guard.session_last_worker.get(sid));
        let prev_url = prev.map(|(url, _)| url.as_str());
        // Consider L1 hot ONLY when the previous worker recently served this session AND
        // its GPU KV cache is not saturated (under heavy long-context concurrency L1 evicts fast
        // to shared Mooncake DRAM, making cross-worker routing cheap).
        let prev_gpu_not_full = prev_url
            .and_then(|u| guard.telemetry.worker(u))
            .filter(|w| w.is_fresh(now))
            .and_then(|w| w.telemetry.gpu_kv_usage_ratio)
            .is_none_or(|ratio| ratio < 0.85);
        let prev_l1_hot = prev_gpu_not_full
            && prev.is_some_and(|(_, at)| {
                now.saturating_duration_since(*at) <= Duration::from_secs(15)
            });
        let group_set = group_id.and_then(|gid| guard.group_workers.get(gid));
        let warm_window = Duration::from_secs(90);
        let shared_dram_warm = session_id
            .and_then(|sid| guard.warm_dram_keys.get(sid))
            .is_some_and(|at| now.saturating_duration_since(*at) <= warm_window)
            || group_id
                .and_then(|gid| guard.warm_dram_keys.get(gid))
                .is_some_and(|at| now.saturating_duration_since(*at) <= warm_window);

        let routing_cands: Vec<RoutingCandidate<'_>> = candidates
            .iter()
            .map(|(url, inflight, inflight_tokens)| RoutingCandidate {
                worker_url: url.as_str(),
                router_inflight: *inflight,
                router_inflight_tokens: *inflight_tokens,
                is_previous_worker: prev_url == Some(url.as_str()),
                hosts_same_group: group_set.is_some_and(|set| set.contains(url)),
            })
            .collect();

        recommend_joint_worker(
            &routing_cands,
            baseline_worker,
            input_tokens,
            prev_l1_hot,
            shared_dram_warm,
            &guard.telemetry,
            &self.config.token_orchestrator,
            now,
        )
    }

    /// Return O(1) cached `x-kv-orchestrator-feedback` header value for normal HTTP responses.
    pub fn feedback_header(&self, session_id: Option<&str>) -> Option<HeaderValue> {
        if !self.bidirectional_feedback_enabled() {
            return None;
        }
        let guard = self.shared.read().ok()?;
        let status = session_id
            .and_then(|sid| guard.session_prefetch_status.get(sid))
            .map(String::as_str);
        guard.feedback.header_for_session(session_id, status)
    }

    /// Return full `ClusterFeedback` JSON snapshot (for `GET /v1/kv/cluster_feedback`).
    pub fn cluster_feedback(&self) -> ClusterFeedback {
        if let Ok(guard) = self.shared.read() {
            guard.feedback.feedback.clone()
        } else {
            FeedbackSnapshot::build(
                &ClusterTelemetry::new(),
                &self.config.token_orchestrator,
                Instant::now(),
            )
            .feedback
        }
    }

    /// Non-blocking notification that an inference turn completed on `worker`,
    /// starting the online rolling tool-wait timer (`tau = 0`) automatically.
    pub fn observe_turn_finished(
        &self,
        session_id: String,
        worker: String,
        tool_name: Option<String>,
        group_id: Option<String>,
    ) {
        if !self.config.token_orchestrator.enabled || session_id.is_empty() {
            return;
        }
        if let Ok(permit) = self.tx.try_reserve() {
            permit.send(Message::TurnFinished(TurnCompletion {
                session_id,
                worker,
                tool_name,
                group_id,
                finished_at: Instant::now(),
            }));
        }
    }

    pub async fn api(&self, value: Value) -> Result<Value, ControlError> {
        let (tx, rx) = oneshot::channel();
        const UNAVAILABLE: ControlError = ControlError::Unavailable(
            "control response unavailable; query with the same message_id",
        );
        self.tx
            .try_send(Message::Api(value, tx))
            .map_err(|error| match error {
                mpsc::error::TrySendError::Full(_) => {
                    ControlError::Capacity("orchestration queue full".into())
                }
                mpsc::error::TrySendError::Closed(_) => UNAVAILABLE,
            })?;
        match tokio::time::timeout(
            Duration::from_millis(
                self.config
                    .rpc_timeout_ms
                    .saturating_mul((self.config.max_workers + 4) as u64),
            ),
            rx,
        )
        .await
        {
            Ok(Ok(value)) => value,
            _ => Err(UNAVAILABLE),
        }
    }

    /// Strip Router-only metadata before Engine deserialization. The configured
    /// caller is trusted; body caller_id is never consulted. Incarnations are
    /// explicit, so legacy session_id alone remains an unknown lifecycle signal.
    pub fn extract(&self, body: Bytes) -> Result<(Bytes, Option<KvContext>), String> {
        if !may_have_kv_context(&body) {
            return Ok((body, None));
        }
        let mut value: Value = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
        let Some(meta) = value.as_object_mut().and_then(|v| v.remove("kv_context")) else {
            return Ok((body, None));
        };
        let meta: KvContext = serde_json::from_value(meta).map_err(|e| e.to_string())?;
        if value
            .get("session_id")
            .is_some_and(|s| s != &json!(meta.session_id))
        {
            return Err("session_id conflicts with kv_context".into());
        }
        for id in [
            &meta.session_id,
            &meta.incarnation,
            &meta.branch_id,
            &meta.request_id,
            &meta.request_incarnation,
        ] {
            if id.is_empty() || id.len() > self.config.limits.max_identifier_bytes {
                return Err("invalid kv_context identity".into());
            }
        }
        // Forward only the native session field used by linker writes.
        if value.get("session_id").is_none() && value.get("session_params").is_none() {
            if let Some(fields) = value.as_object_mut() {
                fields.insert("session_id".into(), Value::String(meta.session_id.clone()));
            }
        }
        Ok((
            Bytes::from(serde_json::to_vec(&value).map_err(|e| e.to_string())?),
            Some(meta),
        ))
    }

    pub fn routed(
        &self,
        context: &KvContext,
        worker: &str,
        tokens: Option<&[u32]>,
        salt: Option<&str>,
        prefetch_end: Option<usize>,
    ) {
        let Some(tokens) = tokens else { return };
        let Ok(permit) = self.tx.try_reserve() else {
            self.dropped_routes.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let max_tokens = if self.config.token_orchestrator.enabled {
            self.config.token_orchestrator.max_session_tokens
        } else {
            MAX_SCOPE_TOKENS
        };
        permit.send(Message::Routed(Box::new(Route {
            context: context.clone(),
            worker: worker.into(),
            // Inference keeps the full input. TokenOrchestrator tracks up to 512K
            // and slices into bounded 16K/32K hybrid segments.
            original_end: tokens.len(),
            tokens: tokens[..tokens.len().min(max_tokens)].to_vec(),
            salt: salt.map(str::to_string),
            observed_at: Instant::now(),
            prefetch_end,
        })));
    }
}

// An escaped JSON key can also spell kv_context. Only fall back for a
// Unicode escape in a key, so escaped content in ordinary prompts stays cheap.
fn may_have_kv_context(body: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(body) else {
        return true;
    };
    if text.contains(r#""kv_context""#) {
        return true;
    }
    if !text.contains(r"\u") {
        return false;
    }
    let mut i = 0;
    while i < body.len() {
        if body[i] != b'"' {
            i += 1;
            continue;
        }
        i += 1;
        let mut unicode = false;
        while i < body.len() && body[i] != b'"' {
            if body[i] == b'\\' {
                i += 1;
                unicode |= body.get(i) == Some(&b'u');
            }
            i += 1;
        }
        i += 1;
        if unicode
            && body
                .get(i..)
                .and_then(|tail| tail.iter().find(|b| !b.is_ascii_whitespace()))
                == Some(&b':')
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn extract_skips_unmarked_bodies_and_scans_escaped_keys() {
        let runtime = Runtime::start(crate::runtime::test_config(), Vec::new)
            .await
            .unwrap();
        let body = Bytes::from_static(br#"{"incomplete": "#);
        let (returned, context) = runtime.extract(body.clone()).unwrap();
        assert_eq!(returned.as_ptr(), body.as_ptr());
        assert_eq!(returned, body);
        assert!(context.is_none());
        assert!(!may_have_kv_context(
            br#"{"messages":[{"content":"hello \u00e9"}]}"#
        ));
        assert!(may_have_kv_context(br#"{"kv_\u0063ontext":{}}"#));
    }

    #[tokio::test]
    async fn extract_accepts_extended_rl_and_agent_kv_context_fields() {
        let runtime = Runtime::start(crate::runtime::test_config(), Vec::new)
            .await
            .unwrap();
        let raw = serde_json::to_vec(&json!({
            "input_ids": [1, 2, 3],
            "kv_context": {
                "session_id": "step0-t1",
                "incarnation": "rl-step-0",
                "branch_id": "main",
                "revision": 8,
                "branch_revision": 8,
                "request_id": "step0-t1-0",
                "request_incarnation": "once",
                "group_id": "step0-grpA",
                "rl_step": 0,
                "group_size": 8,
                "tool_name": "pytest",
                "remaining_group_trajectories": 6,
                "weight_update_imminent": false,
                "oracle_tool_wait_s": 3.5,
                "oracle_is_final_turn": false
            }
        }))
        .unwrap();
        let (forwarded, ctx) = runtime.extract(Bytes::from(raw)).unwrap();
        let ctx = ctx.expect("kv_context parsed");
        assert_eq!(ctx.group_id.as_deref(), Some("step0-grpA"));
        assert_eq!(ctx.tool_name.as_deref(), Some("pytest"));
        assert_eq!(ctx.ideal_tool_wait_s, Some(3.5));
        let forwarded_val: Value = serde_json::from_slice(&forwarded).unwrap();
        assert!(forwarded_val.get("kv_context").is_none());
        assert_eq!(forwarded_val["session_id"], "step0-t1");
    }
}
