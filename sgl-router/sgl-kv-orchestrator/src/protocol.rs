// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Router API and storage hint protocol.

use crate::models::{Compatibility, PrefixTarget};
use serde::{Deserialize, Serialize};

use std::collections::HashSet;

pub const PAGE_HASH_SCHEME: &str = "sglang.storage.sha256.u32le.v1";
pub const HASH_SCHEME: &str = "sglang.sha256.u32le.i64.v1";
pub const MAX_INTEGER: u64 = (1 << 53) - 1;
pub(crate) const MAX_TIME_MS: u64 = 86_400_000;
pub(crate) const MAX_TTL_SECONDS: f64 = 31_536_000.0;
pub(crate) const MAX_SCOPE_TOKENS: usize = 65_536;
pub(crate) const MAX_SESSION_TOKENS: usize = 524_288;

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlKind {
    Capabilities,
    Feedback,
    ClusterFeedback,
    Query,
    Cancel,
    Submit,
    SessionEvent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SessionEvent {
    TaskStarted,
    #[serde(alias = "session_finished")]
    TaskFinished,
    TaskCancelled,
    RequestObserved,
    RequestFinished,
    Prepare,
    Resume,
    ToolWait,
    RequestStarted,
    #[serde(alias = "session_compacted")]
    Compaction,
    SuppressL3Write,
    WeightUpdate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Action {
    #[serde(rename = "sglang.prefetch", alias = "prefetch")]
    Prefetch,
    #[serde(rename = "sglang.pin", alias = "pin")]
    Pin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PinMode {
    Acquire,
    Renew,
    Release,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidPayload,
    Unsupported,
}

fn valid_text(text: &str) -> bool {
    (1..=256).contains(&text.chars().count())
}

pub(crate) fn validate_compatibility(c: &Compatibility) -> Result<(), Error> {
    if ![&c.namespace, &c.layout_id]
        .into_iter()
        .all(|s| valid_text(s))
        || !matches!(c.hash_scheme.as_str(), HASH_SCHEME | PAGE_HASH_SCHEME)
        || c.cache_salt
            .as_ref()
            .is_some_and(|s| s.chars().count() > 256)
        || !(1..=256).contains(&c.page_size)
        || !(1..=64).contains(&c.components.len())
        || c.components.iter().any(|s| !valid_text(s))
        || c.components.iter().collect::<HashSet<_>>().len() != c.components.len()
    {
        return Err(Error::InvalidPayload);
    }
    Ok(())
}

pub(crate) fn validate_prefix(prefix: &PrefixTarget) -> Result<(), Error> {
    validate_compatibility(&prefix.compatibility)?;
    let page = prefix.compatibility.page_size;
    if prefix.kind != "prefix"
        || prefix.start_token != 0
        || prefix.token_ids.is_some() == prefix.page_hashes.is_some()
        || prefix.page_hashes.is_some() != (prefix.compatibility.hash_scheme == PAGE_HASH_SCHEME)
        || prefix.page_hashes.as_ref().is_some_and(|h| {
            h.len() as u64 != prefix.end_token / page
                || h.iter().any(|v| {
                    v.len() != 64
                        || !v
                            .bytes()
                            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
                })
        })
        || prefix.start_token >= prefix.end_token
        || prefix.end_token > MAX_SCOPE_TOKENS as u64
        || !prefix.end_token.is_multiple_of(page)
        || prefix
            .token_ids
            .as_ref()
            .is_some_and(|ids| ids.len() as u64 != prefix.end_token)
    {
        return Err(Error::InvalidPayload);
    }
    Ok(())
}

use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Task {
    pub session_id: String,
    pub incarnation: String,
}

#[derive(Default, Deserialize)]
pub(crate) struct Request {
    pub kind: Option<ControlKind>,
    pub task: Option<Task>,
    pub parent: Option<Task>,
    pub session_id: Option<String>,
    pub incarnation: Option<String>,
    pub message_id: Option<String>,
    pub event_id: Option<String>,
    pub event: Option<SessionEvent>,
    pub revision: Option<u64>,
    pub branch_revision: Option<u64>,
    pub branch_id: Option<String>,
    pub request_id: Option<String>,
    pub request_incarnation: Option<String>,
    pub cache_salt: Option<String>,
    pub input_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub cascade: bool,
    pub action: Option<Action>,
    pub mode: Option<PinMode>,
    pub claim_id: Option<String>,
    pub ttl_seconds: Option<f64>,
    pub ttl_ms: Option<u64>,
    pub timeout_ms: Option<u64>,
    pub delay_ms: Option<u64>,
    pub worker_url: Option<String>,
    #[serde(default, deserialize_with = "optional_target")]
    pub target: Option<Selector>,
    pub priority: Option<i32>,
    pub required_protection: Option<String>,
    pub location: Option<Location>,
    pub source: Option<Location>,
    pub destination: Option<Location>,
    // TokenOrchestrator additive lifecycle & RL rollout fields.
    pub group_id: Option<String>,
    pub rl_step: Option<u64>,
    pub group_size: Option<u32>,
    pub tool_name: Option<String>,
    pub reason: Option<String>,
    #[serde(default)]
    pub early_stop: bool,
    pub compaction_watermark_tokens: Option<u64>,
    pub fork_parent_session_id: Option<String>,
    pub remaining_active_trajs: Option<u32>,
    #[serde(default)]
    pub invalidate_all: bool,
    pub scope: Option<String>,
    #[serde(alias = "oracle_tool_wait_s")]
    pub ideal_tool_wait_s: Option<f64>,
    #[serde(alias = "oracle_is_final_turn")]
    pub ideal_is_final_turn: Option<bool>,
}

#[derive(Clone, Deserialize)]
pub(crate) struct Location {
    pub tier: String,
    pub backend: Option<String>,
    pub backend_namespace: Option<String>,
    pub engine_id: Option<String>,
}

fn optional_target<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Selector>, D::Error> {
    let target = Option::<serde_json::Value>::deserialize(deserializer)?;
    target
        .filter(|value| !value.as_object().is_some_and(|fields| fields.is_empty()))
        .map(serde_json::from_value)
        .transpose()
        .map_err(serde::de::Error::custom)
}

#[derive(Clone, Default, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum Selector {
    #[default]
    Session,
    StoredSession,
    Branch {
        branch_id: String,
        revision: Option<u64>,
    },
    Request {
        request_id: String,
        request_incarnation: String,
    },
    Prefix {
        #[serde(flatten)]
        fields: PrefixFields,
    },
}

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct PrefixFields {
    pub compatibility: Compatibility,
    pub start_token: u64,
    pub end_token: u64,
    pub token_ids: Option<Vec<u32>>,
    pub page_hashes: Option<Vec<String>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Hint {
    Prefetch,
    Pin,
    Attach,
    SessionPrefetch,
    SessionPin,
    Unpin,
    Close,
    Inspect,
    // TokenOrchestrator v2 additive Hint primitives.
    TierPolicy,
    ReleaseSegment,
    PrefetchSegment,
    CancelPrefetch,
    RecomputeAdvice,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Status {
    Queued,
    Running,
    Submitted,
    #[serde(alias = "ok")]
    Completed,
    Partial,
    Missing,
    Deferred,
    Unsupported,
    Failed,
    #[serde(alias = "canceled")]
    Cancelled,
    Expired,
    Skipped,
    Unknown,
}

impl Status {
    pub fn pending(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TierScope {
    Segment,
    Session,
    Pool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TierMode {
    PreferDram,
    Normal,
    DeprioritizeL2,
    SuppressL3Write,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TierPolicyPayload {
    pub scope: TierScope,
    pub mode: TierMode,
    pub priority_score: f32,
    pub ttl_ms: u64,
    pub revision: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseReason {
    Finished,
    Compacted,
    EarlyStop,
    BranchDead,
    WorkerSwitch,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleasePayload {
    pub reason: ReleaseReason,
    #[serde(default = "default_true")]
    pub cancel_inflight_prefetch: bool,
    #[serde(default)]
    pub evict_from_store: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefetchPriorityClass {
    OnDemand,
    High,
    Normal,
    Background,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefetchTargetScope {
    SharedDram,
    WorkerLocal,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrefetchPayload {
    pub priority_class: PrefetchPriorityClass,
    pub priority_score: f32,
    pub byte_budget: u64,
    pub cancelable: bool,
    pub cancel_token: String,
    pub target_scope: PrefetchTargetScope,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecomputeScope {
    Segment,
    WorkerThreshold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecomputeDecision {
    SkipL3Read,
    AllowL3Read,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecomputeAdvicePayload {
    pub scope: RecomputeScope,
    pub decision: RecomputeDecision,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_recompute_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dram_only_from_token: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_io_queue_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_tok_per_sec: Option<f64>,
    pub ttl_ms: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiverCapabilities {
    #[serde(default)]
    pub ssd_prefetch: bool,
    #[serde(default)]
    pub object_soft_pin: bool,
    #[serde(default)]
    pub replica_desc: bool,
    #[serde(default)]
    pub session_4519: bool,
    #[serde(default)]
    pub max_ttl_ms: u64,
    #[serde(default)]
    pub max_prefetch_concurrency: usize,
    #[serde(default)]
    pub max_prefetch_bps: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkerTelemetry {
    #[serde(default)]
    pub ts_ms: u64,
    #[serde(default)]
    pub window_ms: u64,
    #[serde(default)]
    pub waiting_reqs: u64,
    #[serde(default)]
    pub running_reqs: u64,
    #[serde(default)]
    pub waiting_tokens: u64,
    #[serde(default)]
    pub t_queue_est_ms: f64,
    #[serde(default)]
    pub gpu_kv_usage_ratio: Option<f64>,
    #[serde(default)]
    pub prefill_tok_per_sec: Option<f64>,
    #[serde(default)]
    pub dram_used_bytes: u64,
    #[serde(default)]
    pub dram_capacity_bytes: u64,
    #[serde(default)]
    pub dram_occupancy: f64,
    #[serde(default)]
    pub dram_eviction_bytes_delta: u64,
    #[serde(default)]
    pub dram_eviction_rate_bps: f64,
    #[serde(default)]
    pub t_io_queue_ewma_ms: f64,
    #[serde(default)]
    pub t_io_queue_p95_ms: f64,
    #[serde(default)]
    pub linker_ssd_stall_ms_delta: u64,
    #[serde(default)]
    pub active_on_demand_reads: u64,
    #[serde(default)]
    pub inflight_load_bytes: u64,
    #[serde(default)]
    pub inflight_prefetch_ops: u64,
    #[serde(default)]
    pub inflight_prefetch_bytes: u64,
    #[serde(default)]
    pub local_load_bw_bps: f64,
    #[serde(default)]
    pub offload_throughput_bps: f64,
    #[serde(default)]
    pub offload_bytes_delta: u64,
    #[serde(default)]
    pub offload_duration_ms_delta: u64,
    #[serde(default)]
    pub suppressed_l3_write_bytes_delta: u64,
    #[serde(default)]
    pub prefetch_submitted_bytes_delta: u64,
    #[serde(default)]
    pub prefetch_canceled_ops_delta: u64,
    #[serde(default)]
    pub prefetch_expired_ops_delta: u64,
    #[serde(default)]
    pub recompute_fallback_count_delta: u64,
    #[serde(default)]
    pub recompute_fallback_tokens_delta: u64,
    // Additive GPU L1 capacity & offload-pressure telemetry (backwards-compatible).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_kv_total_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_kv_evictable_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_l1_hit_ratio: Option<f64>,
    #[serde(default)]
    pub linker_offloads_in_flight: u64,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct Domain {
    pub pool: String,
    pub tenant: String,
    pub namespace: String,
    pub layout_id: String,
    pub page_size: u64,
    /// Logical component -> number of trailing pages (zero means all pages).
    pub windows: BTreeMap<String, usize>,
}

impl Domain {
    pub fn compatibility(&self, salt: Option<String>) -> Compatibility {
        Compatibility {
            namespace: self.namespace.clone(),
            layout_id: self.layout_id.clone(),
            page_size: self.page_size,
            components: self.windows.keys().cloned().collect(),
            cache_salt: salt,
            hash_scheme: HASH_SCHEME.into(),
        }
    }
    pub fn accepts(&self, prefix: &PrefixTarget) -> bool {
        let mut expected = self.compatibility(prefix.compatibility.cache_salt.clone());
        expected
            .hash_scheme
            .clone_from(&prefix.compatibility.hash_scheme);
        prefix.compatibility == expected
            && prefix
                .key_namespace
                .as_ref()
                .is_none_or(|pool| pool == &self.pool)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Backend {
    Mooncake,
    Linker,
}

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct Registration {
    pub backend: Backend,
    pub workers: Vec<String>,
    pub domain: Domain,
    pub actions: Vec<Hint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<ReceiverCapabilities>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<WorkerTelemetry>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Update {
    pub status: Status,
    pub code: Option<String>,
    #[serde(default)]
    pub submitted: u64,
    #[serde(default)]
    pub missing: u64,
    pub pinned: Option<bool>,
    #[serde(default)]
    pub submitted_bytes: u64,
    #[serde(default)]
    pub skipped_dram_pages: u64,
    #[serde(default)]
    pub skipped_budget_pages: u64,
    #[serde(default)]
    pub non_retractable_bytes: u64,
    #[serde(default)]
    pub affected_pages: u64,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<WorkerTelemetry>,
}

impl Update {
    pub fn new(status: Status) -> Self {
        Self {
            status,
            code: None,
            submitted: 0,
            missing: 0,
            pinned: None,
            submitted_bytes: 0,
            skipped_dram_pages: 0,
            skipped_budget_pages: 0,
            non_retractable_bytes: 0,
            affected_pages: 0,
            elapsed_ms: 0,
            telemetry: None,
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum Incoming {
    Register(Registration),
    Telemetry {
        #[serde(default)]
        worker_url: Option<String>,
        telemetry: WorkerTelemetry,
    },
    Reply {
        id: String,
        update: Update,
    },
}

#[derive(Serialize)]
pub(crate) struct Delivery<'a> {
    pub id: &'a str,
    pub domain: &'a Domain,
    pub session_id: &'a str,
    pub action: Hint,
    pub deadline_ms: u64,
    pub max_objects: usize,
    pub pages: &'a [String],
    /// Per-component deadlines aligned with the component's page range.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub deadlines: BTreeMap<String, Vec<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segment_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_range: Option<[u64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tier_policy: Option<&'a TierPolicyPayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release: Option<&'a ReleasePayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefetch: Option<&'a PrefetchPayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancel_token: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recompute: Option<&'a RecomputeAdvicePayload>,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ClaimState {
    Active,
    Released,
    Expired,
    Unknown,
}
