// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Authenticated, point-to-point hint delivery and telemetry ingestion.
//! Only registered peers can receive work or report worker telemetry.

use crate::{protocol::*, OrchestrationConfig};
use bytes::Bytes;
use ring::hmac;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use zeromq::{RouterSocket, Socket, SocketRecv, SocketSend, ZmqMessage};

const HEARTBEAT_EXPIRY: Duration = Duration::from_secs(5);

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(crate) enum TransportEvent {
    Registered {
        workers: Vec<String>,
        domain: Domain,
        capabilities: Option<ReceiverCapabilities>,
        telemetry: Option<WorkerTelemetry>,
    },
    Telemetry {
        worker_url: String,
        pool: String,
        telemetry: WorkerTelemetry,
    },
    Reply {
        peer: Bytes,
        id: String,
        update: Update,
    },
}

pub(super) struct Transport {
    socket: RouterSocket,
    secret: hmac::Key,
    peers: BTreeMap<Bytes, (Registration, Instant)>,
    max_bytes: usize,
    max_peers: usize,
}

impl Transport {
    pub async fn bind(config: &OrchestrationConfig) -> anyhow::Result<Self> {
        let mut socket = RouterSocket::new();
        socket.bind(&config.hint_endpoint).await?;
        Ok(Self {
            socket,
            secret: hmac::Key::new(hmac::HMAC_SHA256, config.hint_secret.as_bytes()),
            peers: BTreeMap::new(),
            max_bytes: config.max_engine_bytes,
            max_peers: config.max_workers.saturating_mul(2),
        })
    }

    pub fn registered(&self) -> impl Iterator<Item = &Registration> {
        self.peers
            .values()
            .filter(|(_, at)| at.elapsed() < HEARTBEAT_EXPIRY)
            .map(|(reg, _)| reg)
    }

    /// Select one compatible peer for `(domain, action)`, preferring Mooncake then matching worker.
    pub fn select(&self, domain: &Domain, action: Hint, worker: &str) -> Option<Bytes> {
        self.peers
            .iter()
            .filter(|(_, (reg, at))| {
                at.elapsed() < HEARTBEAT_EXPIRY
                    && &reg.domain == domain
                    && reg.actions.contains(&action)
            })
            .min_by_key(|(_, (reg, _))| (reg.backend, !reg.workers.iter().any(|url| url == worker)))
            .map(|(peer, _)| peer.clone())
    }

    /// Select the exact peer owning `worker` for worker-scoped hints (e.g. `RECOMPUTE_ADVICE`).
    pub fn select_exact_worker(
        &self,
        domain: &Domain,
        action: Hint,
        worker: &str,
    ) -> Option<Bytes> {
        self.peers
            .iter()
            .filter(|(_, (reg, at))| {
                at.elapsed() < HEARTBEAT_EXPIRY
                    && &reg.domain == domain
                    && reg.actions.contains(&action)
                    && reg.workers.iter().any(|url| url == worker)
            })
            .min_by_key(|(_, (reg, _))| reg.backend)
            .map(|(peer, _)| peer.clone())
    }

    /// Select ALL registered peers supporting `action` inside `domain` (e.g. `scope="pool"` fan-out).
    pub fn select_all_in_domain(&self, domain: &Domain, action: Hint) -> Vec<(Bytes, String)> {
        self.peers
            .iter()
            .filter(|(_, (reg, at))| {
                at.elapsed() < HEARTBEAT_EXPIRY
                    && &reg.domain == domain
                    && reg.actions.contains(&action)
            })
            .filter_map(|(peer, (reg, _))| {
                reg.workers.first().map(|url| (peer.clone(), url.clone()))
            })
            .collect()
    }

    /// Select ALL registered peers across all domains supporting `action` (e.g. cluster `weight_update`).
    pub fn select_all_for_action(&self, action: Hint) -> Vec<(Bytes, Domain, String)> {
        self.peers
            .iter()
            .filter(|(_, (reg, at))| {
                at.elapsed() < HEARTBEAT_EXPIRY && reg.actions.contains(&action)
            })
            .filter_map(|(peer, (reg, _))| {
                reg.workers
                    .first()
                    .map(|url| (peer.clone(), reg.domain.clone(), url.clone()))
            })
            .collect()
    }

    /// Return all active worker URLs in `domain` whose peer supports `action`.
    pub fn workers_in_domain(&self, domain: &Domain, action: Hint) -> Vec<String> {
        let mut urls = Vec::new();
        for (reg, at) in self.peers.values() {
            if at.elapsed() < HEARTBEAT_EXPIRY
                && &reg.domain == domain
                && reg.actions.contains(&action)
            {
                for url in &reg.workers {
                    if !urls.contains(url) {
                        urls.push(url.clone());
                    }
                }
            }
        }
        urls
    }

    /// Resolve a peer identity back to its primary worker URL and pool name.
    pub fn peer_worker_and_pool(&self, peer: &Bytes) -> Option<(String, String)> {
        let (reg, at) = self.peers.get(peer)?;
        if at.elapsed() >= HEARTBEAT_EXPIRY {
            return None;
        }
        Some((reg.workers.first()?.clone(), reg.domain.pool.clone()))
    }

    /// Resolve a telemetry frame's `worker_url` strictly within the authenticated peer's
    /// registered `workers` list (rejecting mismatched/unowned worker URLs).
    pub fn resolve_peer_worker_url(
        &self,
        peer: &Bytes,
        requested_url: Option<String>,
    ) -> Option<(String, String)> {
        let (reg, at) = self.peers.get(peer)?;
        if at.elapsed() >= HEARTBEAT_EXPIRY {
            return None;
        }
        let worker_url = match requested_url {
            Some(url) => {
                if !reg.workers.iter().any(|w| w == &url) {
                    tracing::warn!(
                        %url,
                        "rejecting telemetry for worker_url not owned by authenticated peer"
                    );
                    return None;
                }
                url
            }
            None => reg.workers.first()?.clone(),
        };
        Some((worker_url, reg.domain.pool.clone()))
    }

    pub async fn receive(&mut self) -> Option<TransportEvent> {
        let msg = match self.socket.recv().await {
            Ok(msg) => msg,
            Err(error) => {
                tracing::warn!(%error, "KV receiver disconnected");
                return None;
            }
        };
        let [peer, signature, payload]: [Bytes; 3] = msg.into_vec().try_into().ok()?;
        if payload.len() > self.max_bytes {
            return None;
        }
        let signed = [&peer[..], &payload[..]].concat();
        hmac::verify(&self.secret, &signed, &signature).ok()?;
        match serde_json::from_slice(&payload).ok()? {
            Incoming::Register(reg) => {
                self.peers
                    .retain(|_, (_, at)| at.elapsed() < HEARTBEAT_EXPIRY);
                if (!self.peers.contains_key(&peer) && self.peers.len() >= self.max_peers)
                    || reg.domain.tenant.is_empty()
                    || reg.domain.pool.is_empty()
                    || reg.workers.is_empty()
                    || reg.actions.is_empty()
                    || validate_compatibility(&reg.domain.compatibility(None)).is_err()
                {
                    return None;
                }
                let event = TransportEvent::Registered {
                    workers: reg.workers.clone(),
                    domain: reg.domain.clone(),
                    capabilities: reg.capabilities.clone(),
                    telemetry: reg.telemetry.clone(),
                };
                self.peers.insert(peer, (reg, Instant::now()));
                Some(event)
            }
            Incoming::Telemetry {
                worker_url,
                telemetry,
            } => {
                let (url, pool) = self.resolve_peer_worker_url(&peer, worker_url)?;
                Some(TransportEvent::Telemetry {
                    worker_url: url,
                    pool,
                    telemetry,
                })
            }
            Incoming::Reply { id, update } if !update.status.pending() => {
                Some(TransportEvent::Reply { peer, id, update })
            }
            _ => None,
        }
    }

    pub async fn send(&mut self, peer: Bytes, hint: &Delivery<'_>) -> anyhow::Result<()> {
        let data = serde_json::to_vec(hint)?;
        anyhow::ensure!(data.len() <= self.max_bytes, "hint exceeds wire budget");
        let mut mac = hmac::Context::with_key(&self.secret);
        mac.update(&peer);
        mac.update(&data);
        let mut msg = ZmqMessage::from(peer);
        msg.push_back(Bytes::copy_from_slice(mac.sign().as_ref()));
        msg.push_back(data.into());
        self.socket.send(msg).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn resolve_peer_worker_url_rejects_unowned_worker() {
        let mut transport = Transport::bind(&crate::runtime::test_config())
            .await
            .unwrap();
        let peer = Bytes::from_static(b"peer-w0");
        let reg = Registration {
            backend: Backend::Linker,
            workers: vec!["http://w0:30000".into()],
            domain: Domain {
                pool: "shared".into(),
                tenant: "default".into(),
                namespace: "model".into(),
                layout_id: "full".into(),
                page_size: 64,
                windows: BTreeMap::from([("kv".into(), 0)]),
            },
            actions: vec![Hint::TierPolicy],
            capabilities: None,
            telemetry: None,
        };
        transport.peers.insert(peer.clone(), (reg, Instant::now()));

        assert_eq!(
            transport.resolve_peer_worker_url(&peer, None),
            Some(("http://w0:30000".into(), "shared".into()))
        );
        assert_eq!(
            transport.resolve_peer_worker_url(&peer, Some("http://w0:30000".into())),
            Some(("http://w0:30000".into(), "shared".into()))
        );
        assert_eq!(
            transport.resolve_peer_worker_url(&peer, Some("http://w1:30000".into())),
            None
        );
    }
}
