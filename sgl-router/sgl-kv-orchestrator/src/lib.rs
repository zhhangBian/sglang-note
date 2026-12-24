// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Session KV orchestration, TokenOrchestrator Past/Present/Future planning,
//! and asynchronous storage hint delivery.

mod config;
pub mod dispatch_gate;
pub mod estimator;
pub mod feedback;
mod ingress;
pub mod models;
pub mod planner;
mod policy;
pub mod protocol;
mod runtime;
pub mod segment;
pub mod session_index;
pub mod telemetry;
mod transport;

pub use config::{OrchestrationConfig, TokenOrchestratorConfig};
pub use dispatch_gate::{
    zero_hint_prefix_session_key, DispatchGate, DispatchGateMetrics, DispatchPermit,
    DispatchRequest, LocalityTier,
};
pub use feedback::{ClusterFeedback, SessionAdvice, FEEDBACK_HEADER_NAME};
pub use ingress::{ControlError, KvContext, Runtime};
pub use planner::{JointRoutingDecision, RoutingCandidate};
