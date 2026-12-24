// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Adapter from the Router's worker registry to session KV orchestration and
//! TokenOrchestrator joint routing / bidirectional feedback.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::{Body, Bytes, HttpBody};
use http_body::{Frame, SizeHint};

pub use sgl_kv_orchestrator::{
    zero_hint_prefix_session_key, ClusterFeedback, ControlError, DispatchPermit, DispatchRequest,
    JointRoutingDecision, KvContext, OrchestrationConfig, Runtime, TokenOrchestratorConfig,
    FEEDBACK_HEADER_NAME,
};

struct TurnCompletionGuard {
    runtime: Option<Arc<Runtime>>,
    session_id: String,
    worker_url: String,
    tool_name: Option<String>,
    group_id: Option<String>,
    _permit: Option<DispatchPermit>,
}

impl Drop for TurnCompletionGuard {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            if !self.session_id.is_empty() {
                runtime.observe_turn_finished(
                    std::mem::take(&mut self.session_id),
                    std::mem::take(&mut self.worker_url),
                    self.tool_name.take(),
                    self.group_id.take(),
                );
            }
        }
    }
}

struct TurnTrackedBody {
    inner: Body,
    _guard: TurnCompletionGuard,
}

impl HttpBody for TurnTrackedBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.get_mut().inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

/// Attach a zero-overhead drop guard to `body` so TokenOrchestrator records turn completion
/// (`tau = 0`) and releases its `DispatchPermit` at the exact end of streaming or buffered decode.
pub(crate) fn track_turn_completion(
    body: Body,
    runtime: Option<Arc<Runtime>>,
    session_id: String,
    worker_url: String,
    tool_name: Option<String>,
    group_id: Option<String>,
    permit: Option<DispatchPermit>,
) -> Body {
    Body::new(TurnTrackedBody {
        inner: body,
        _guard: TurnCompletionGuard {
            runtime,
            session_id,
            worker_url,
            tool_name,
            group_id,
            _permit: permit,
        },
    })
}

use crate::{
    discovery::{ModelId, WorkerId, WorkerMode},
    state::{
        kv_events::{CacheNamespace, RadixTreePrefixProvider},
        load_monitor::router_inflight_load::RouterInflightLoadRegistry,
    },
    workers::{Worker, WorkerRegistry},
};

pub(crate) async fn start(
    config: OrchestrationConfig,
    registry: Arc<WorkerRegistry>,
    model: ModelId,
) -> anyhow::Result<Arc<Runtime>> {
    Runtime::start(config, move || {
        let mut workers = registry.healthy_workers_for(&model);
        workers.retain(|w| matches!(w.mode(), WorkerMode::Plain | WorkerMode::Prefill));
        workers.sort_by(|a, b| {
            a.router_inflight_load()
                .cmp(&b.router_inflight_load())
                .then_with(|| a.id.0.cmp(&b.id.0))
        });
        workers.into_iter().map(|w| w.url.clone()).collect()
    })
    .await
}

/// Evaluate TokenOrchestrator joint routing (`min_w(T_queue(w) + T_load(s,w))`) across
/// healthy plain/prefill workers for `model`, incorporating live per-worker in-flight
/// request and prefill-token load, and returning a replacement worker only when expected
/// total wait improves beyond the hysteresis switch margin.
#[allow(clippy::too_many_arguments)]
pub(crate) fn recommend_joint_worker(
    runtime: &Runtime,
    registry: &WorkerRegistry,
    inflight_load: &RouterInflightLoadRegistry,
    model: &ModelId,
    excluded: &[WorkerId],
    baseline: &Worker,
    session_id: Option<&str>,
    group_id: Option<&str>,
    input_tokens: u64,
) -> Option<Arc<Worker>> {
    if !runtime.joint_routing_enabled() {
        return None;
    }
    let workers: Vec<Arc<Worker>> = registry
        .healthy_workers_for(model)
        .into_iter()
        .filter(|w| {
            matches!(w.mode(), WorkerMode::Plain | WorkerMode::Prefill) && !excluded.contains(&w.id)
        })
        .collect();
    if workers.len() <= 1 {
        return None;
    }
    let candidates: Vec<(String, usize, usize)> = workers
        .iter()
        .map(|w| {
            (
                w.url.clone(),
                w.router_inflight_load(),
                inflight_load.prefill_load(&w.id),
            )
        })
        .collect();
    let decision = runtime.recommend_worker(
        &candidates,
        &baseline.url,
        session_id,
        group_id,
        input_tokens,
    )?;
    if !decision.switched_from_baseline {
        return None;
    }
    workers
        .into_iter()
        .find(|w| w.url == decision.selected_worker)
}

/// Acquire a Router-side Working-Set Cohort Dispatch Gate permit and selected worker.
/// Works seamlessly both with explicit `kv_context` / session headers AND with zero-hint
/// clients (via Router Radix-tree >=50% prefix match and leading-token prefix fingerprinting).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn acquire_dispatch_permit(
    runtime: &Runtime,
    registry: &WorkerRegistry,
    prefix_provider: Option<&RadixTreePrefixProvider>,
    model: &ModelId,
    excluded: &[WorkerId],
    baseline: &Worker,
    explicit_session_id: Option<&str>,
    group_id: Option<&str>,
    tokens: Option<&[u32]>,
    cache_namespace: &CacheNamespace,
    sequence_tokens: u64,
    lookahead_eligible: bool,
) -> Option<(Arc<Worker>, DispatchPermit)> {
    if !runtime.dispatch_gate_enabled() {
        return None;
    }
    let workers: Vec<Arc<Worker>> = registry
        .healthy_workers_for(model)
        .into_iter()
        .filter(|w| {
            matches!(w.mode(), WorkerMode::Plain | WorkerMode::Prefill) && !excluded.contains(&w.id)
        })
        .collect();
    if workers.is_empty() {
        return None;
    }
    let (session_key, is_synthetic_key) = match explicit_session_id.filter(|s| !s.is_empty()) {
        Some(sid) => (sid.to_owned(), false),
        None => match tokens.filter(|t| !t.is_empty()) {
            Some(toks) => (zero_hint_prefix_session_key(toks), true),
            None => (String::new(), true),
        },
    };
    let radix_l1_worker = prefix_provider
        .zip(tokens)
        .and_then(|(provider, toks)| provider.match_request_tokens(toks, cache_namespace))
        .and_then(|sig| {
            let query_blocks = sig.query_blocks;
            if query_blocks == 0 {
                return None;
            }
            let sgl_kv_indexer::PrefixOutcome::Matched { matches, .. } = sig.outcome else {
                return None;
            };
            matches
                .into_iter()
                .filter(|m| workers.iter().any(|w| w.url == m.address))
                .filter(|m| (m.matched_prefix_blocks as usize).saturating_mul(2) >= query_blocks)
                .max_by_key(|m| m.matched_prefix_blocks)
                .map(|m| m.address)
        });
    let candidates: Vec<String> = workers.iter().map(|w| w.url.clone()).collect();
    let shared_dram_warm = runtime.is_shared_dram_warm(explicit_session_id, group_id);
    let permit = runtime
        .acquire_dispatch_permit(DispatchRequest {
            session_key,
            is_synthetic_key,
            group_key: group_id.map(str::to_owned),
            candidates,
            baseline_worker: baseline.url.clone(),
            radix_l1_worker,
            sequence_tokens: sequence_tokens.max(1),
            shared_dram_warm,
            lookahead_eligible,
        })
        .await?;
    let selected = workers.into_iter().find(|w| w.url == permit.worker_url())?;
    Some((selected, permit))
}
