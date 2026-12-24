# SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
# SPDX-License-Identifier: Apache-2.0

"""In-repo ZMQ DEALER Hint Receiver & TP-rank policy mirror for MooncakeDirectLinker.

Implements Path A (Router ZMQ ROUTER <-> Linker ZMQ DEALER) directly on top of
pyzmq + Mooncake 0.3.14 native object APIs (ExistOptions, ReplicateConfig
SoftPinAction, batch_get_replica_desc, batch_remove) without requiring out-of-tree
`mooncake.session_hints` or `#4519` Master session RPCs.

Wire protocol strictly matches `sgl-router/sgl-kv-orchestrator/src/{protocol,transport}.rs`
(both RFC #45189 legacy hints and TokenOrchestrator v2 extensions).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

from sglang.srt.mem_cache.storage.mooncake_store.token_orchestrator_policy import (
    DEFAULT_EST_OBJECT_BYTES,
    DEFAULT_HIGH_PRIORITY_YIELD_CAP_S,
    DEFAULT_MAX_MASTER_PROMOTION_IN_FLIGHT,
    DEFAULT_MAX_PREFETCH_BPS,
    DEFAULT_MAX_PREFETCH_CONCURRENCY,
    DEFAULT_MAX_TTL_MS,
    DEFAULT_PREFETCH_BURST_BYTES,
    DEFAULT_PREFETCH_CHUNK_PAGES,
    DEFAULT_PREFETCH_DEDUP_TTL_S,
    BoundedPolicyTable,
    LinkerTelemetryCollector,
    PrefetchScheduler,
    expand_layout_keys,
)

logger = logging.getLogger(__name__)

DEFAULT_HEARTBEAT_INTERVAL_S = 1.0
DEFAULT_TELEMETRY_INTERVAL_MS = 500
DEFAULT_MAX_WIRE_BYTES = 8 * 1024 * 1024
DEFAULT_REMOVE_CHUNK_KEYS = 256
DEFAULT_MAX_PENDING_REMOVE_BATCHES = 64
_EPOCH_MS_THRESHOLD = 1_000_000_000_000  # Distinguish Unix epoch ms vs relative ms


def compute_layout_id(layout: dict[str, Any]) -> str:
    """Deterministic 32-hex layout fingerprint shared by homogeneous workers."""
    canonical = json.dumps(layout, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(canonical).hexdigest()[:32]


def build_domain(
    config: dict[str, Any], layout: dict[str, Any], tenant_id: str
) -> dict[str, Any]:
    """Construct the exact `protocol::Domain` dict expected by sgl-router."""
    windows = {
        str(pool["pool"]): int(pool.get("trailing_pages", 0))
        for pool in layout.get("pools", ())
    }
    pool = str(config.get("pool") or config.get("storage_pool") or "default")
    tenant = str(config.get("tenant") or tenant_id or "default")
    namespace = str(config.get("namespace") or "default")
    return {
        "pool": pool,
        "tenant": tenant,
        "namespace": namespace,
        "layout_id": compute_layout_id(layout),
        "page_size": int(layout["page_size"]),
        "windows": windows,
    }


def sign_frame(secret_bytes: bytes, peer_id: bytes, payload: bytes) -> bytes:
    return hmac.new(secret_bytes, peer_id + payload, hashlib.sha256).digest()


def verify_frame(
    secret_bytes: bytes, peer_id: bytes, signature: bytes, payload: bytes
) -> bool:
    expected = sign_frame(secret_bytes, peer_id, payload)
    return hmac.compare_digest(expected, signature)


class LocalPolicyBroadcaster:
    """Ephemeral localhost ZMQ PUB socket mirroring TIER_POLICY / RELEASE_SEGMENT
    from TP0 to TP1..TP(k-1) on the same worker without touching the Scheduler."""

    def __init__(self, secret: str) -> None:
        import zmq

        self._secret_bytes = secret.encode("utf-8")
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.PUB)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.bind("tcp://127.0.0.1:0")
        self.endpoint: str = self._sock.getsockopt_string(zmq.LAST_ENDPOINT)
        self._lock = threading.Lock()
        self._closed = False

    def publish(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        payload = json.dumps(event, separators=(",", ":")).encode("utf-8")
        sig = hmac.new(self._secret_bytes, payload, hashlib.sha256).digest()
        with self._lock:
            if not self._closed:
                try:
                    self._sock.send_multipart([sig, payload], flags=1)  # NOBLOCK
                except Exception:
                    logger.debug("Local policy publish dropped", exc_info=True)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._sock.close(linger=0)
            finally:
                self._ctx.term()


class LocalPolicySubscriber:
    """Daemon ZMQ SUB thread on TP1..TP(k-1) mirroring TP0 policy updates."""

    def __init__(
        self,
        endpoint: str,
        secret: str,
        policy_table: BoundedPolicyTable,
    ) -> None:
        self._endpoint = endpoint
        self._secret_bytes = secret.encode("utf-8")
        self._policy_table = policy_table
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run,
            name="tokencache-policy-sub",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        import zmq

        ctx = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.connect(self._endpoint)
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        try:
            while not self._stop.is_set():
                events = dict(poller.poll(timeout=50))
                if sock not in events:
                    continue
                while True:
                    try:
                        frames = sock.recv_multipart(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    if len(frames) != 2:
                        continue
                    sig, payload = frames
                    expected = hmac.new(
                        self._secret_bytes, payload, hashlib.sha256
                    ).digest()
                    if not hmac.compare_digest(expected, sig):
                        continue
                    try:
                        msg = json.loads(payload)
                    except (ValueError, TypeError):
                        logger.debug("Dropped malformed JSON on local policy sub")
                        continue
                    self._apply(msg)
        finally:
            sock.close(linger=0)
            ctx.term()

    def _apply(self, msg: dict[str, Any]) -> None:
        op = msg.get("op")
        if op == "tier_policy":
            self._policy_table.apply_tier_policy(
                scope=str(msg.get("scope", "segment")),
                mode=str(msg.get("mode", "normal")),
                ttl_ms=msg.get("ttl_ms"),
                session_id=str(msg.get("session_id", "")),
                segment_id=str(msg.get("segment_id", "")),
                pages=msg.get("pages", ()),
                priority_score=float(msg.get("priority_score", 0.0)),
                revision=int(msg.get("revision", 0)),
                reason=msg.get("reason"),
            )
        elif op == "release_segment":
            self._policy_table.release_segment(
                session_id=str(msg.get("session_id", "")),
                segment_id=str(msg.get("segment_id", "")),
                pages=msg.get("pages", ()),
            )

    def close(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None


class LinkerHintReceiver:
    """Path A ZMQ DEALER Hint Receiver embedded in MooncakeDirectLinker (TP0/PP0)."""

    def __init__(
        self,
        *,
        storage: Any,
        config: dict[str, Any],
        layout: dict[str, Any],
        tenant_id: str,
        policy_table: BoundedPolicyTable,
        telemetry: LinkerTelemetryCollector,
        policy_broadcaster: LocalPolicyBroadcaster | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock_ms: Callable[[], int] = lambda: int(time.time() * 1000),
    ) -> None:
        self.storage = storage
        self.store = getattr(storage, "store", storage)
        self.config = dict(config)
        self.layout = layout
        self.tenant_id = str(tenant_id or "default")
        self.policy_table = policy_table
        self.telemetry = telemetry
        self._broadcaster = policy_broadcaster
        self._clock = clock
        self._wall_clock_ms = wall_clock_ms

        self.endpoint: str = str(self.config["endpoint"])
        self._secret_bytes: bytes = str(self.config["secret"]).encode("utf-8")
        raw_workers = self.config.get("workers") or ()
        self.workers: list[str] = [str(w) for w in raw_workers if w]
        if not self.workers:
            raise ValueError("session_hints config requires at least one worker URL")
        self.primary_worker: str = self.workers[0]
        self.domain = build_domain(self.config, layout, self.tenant_id)
        self.max_wire_bytes = int(
            self.config.get("max_wire_bytes", DEFAULT_MAX_WIRE_BYTES)
        )
        self.heartbeat_interval_s = max(
            0.1, float(self.config.get("heartbeat_interval_s", DEFAULT_HEARTBEAT_INTERVAL_S))
        )
        self.telemetry_interval_s = max(
            0.1,
            float(
                self.config.get(
                    "telemetry_interval_ms", DEFAULT_TELEMETRY_INTERVAL_MS
                )
            )
            / 1000.0,
        )

        # Deterministic, unique peer identity per worker process.
        worker_digest = hashlib.sha256(
            f"{self.primary_worker}:{self.domain['layout_id']}:{os.getpid()}".encode()
        ).hexdigest()[:16]
        self._peer_id: bytes = f"linker-{worker_digest}".encode()

        # Probe real Mooncake runtime capabilities dynamically.
        self._has_ssd_prefetch = bool(
            getattr(storage, "make_prefetch_exist_options", lambda: None)() is not None
        )
        self._has_object_soft_pin = bool(
            getattr(storage, "_supports_soft_pin", False)
            or hasattr(self.store, "batch_update_soft_pin")
        )
        self._has_replica_desc = bool(
            getattr(storage, "_supports_replica_desc", False)
            or hasattr(self.store, "batch_get_replica_desc")
        )
        self._has_session_4519 = all(
            hasattr(self.store, m)
            for m in (
                "attach_kv_session",
                "pin_kv_session",
                "unpin_kv_session",
                "close_kv_session",
                "list_kv_session_keys",
            )
        )

        self.actions: list[str] = [
            "prefetch",
            "pin",
            "tier_policy",
            "release_segment",
            "prefetch_segment",
            "cancel_prefetch",
            "recompute_advice",
        ]
        if self._has_session_4519:
            self.actions.extend(
                ["attach", "session_pin", "session_prefetch", "unpin", "close"]
            )

        self._outbound: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()

        max_conc = int(
            self.config.get("max_prefetch_concurrency", DEFAULT_MAX_PREFETCH_CONCURRENCY)
        )
        max_bps = int(self.config.get("max_prefetch_bps", DEFAULT_MAX_PREFETCH_BPS))
        max_burst = int(
            self.config.get("max_prefetch_burst_bytes", DEFAULT_PREFETCH_BURST_BYTES)
        )
        chunk_pages = int(
            self.config.get("prefetch_chunk_pages", DEFAULT_PREFETCH_CHUNK_PAGES)
        )
        dedup_ttl_s = float(
            self.config.get("prefetch_dedup_ttl_s", DEFAULT_PREFETCH_DEDUP_TTL_S)
        )
        high_yield_cap_s = float(
            self.config.get(
                "high_priority_yield_cap_s", DEFAULT_HIGH_PRIORITY_YIELD_CAP_S
            )
        )
        max_master_promo = int(
            self.config.get(
                "max_master_promotion_in_flight",
                DEFAULT_MAX_MASTER_PROMOTION_IN_FLIGHT,
            )
        )
        est_obj_bytes = int(
            self.config.get("est_object_bytes", DEFAULT_EST_OBJECT_BYTES)
        )
        self._est_object_bytes = max(1, est_obj_bytes)

        replica_fn = (
            self._replica_residency
            if self._has_replica_desc
            else None
        )
        self.prefetch_scheduler = PrefetchScheduler(
            layout=self.layout,
            policy_table=self.policy_table,
            telemetry=self.telemetry,
            prefetch_fn=self._prefetch_exist_batch,
            replica_residency_fn=replica_fn,
            reply_fn=self._enqueue_reply,
            max_concurrency=max_conc,
            max_prefetch_bps=max_bps,
            max_burst_bytes=max_burst,
            chunk_pages=chunk_pages,
            dedup_ttl_s=dedup_ttl_s,
            high_priority_yield_cap_s=high_yield_cap_s,
            max_master_promotion_in_flight=max_master_promo,
            est_object_bytes=self._est_object_bytes,
            clock=self._clock,
        )

        self._remove_chunk_keys = max(
            1, int(self.config.get("remove_chunk_keys", DEFAULT_REMOVE_CHUNK_KEYS))
        )
        self._max_pending_remove_batches = max(
            1,
            int(
                self.config.get(
                    "max_pending_remove_batches",
                    DEFAULT_MAX_PENDING_REMOVE_BATCHES,
                )
            ),
        )
        self._remove_queue: queue.Queue[list[str] | None] = queue.Queue(
            maxsize=self._max_pending_remove_batches
        )
        self._remove_stats_lock = threading.Lock()
        self._remove_stats: dict[str, int] = {
            "enqueued_batches": 0,
            "enqueued_keys": 0,
            "dropped_batches": 0,
            "dropped_keys": 0,
            "completed_batches": 0,
            "completed_chunks": 0,
            "completed_keys": 0,
            "failed_chunks": 0,
        }

        self._stop = threading.Event()
        self._remove_thread: threading.Thread | None = None
        self._thread: threading.Thread | None = None

    def _prefetch_exist_batch(self, keys: list[str]) -> list[int]:
        if hasattr(self.storage, "batch_exist_with_prefetch"):
            return list(self.storage.batch_exist_with_prefetch(keys))
        return list(self.store.batch_is_exist(keys))

    def _replica_residency(
        self, keys: list[str]
    ) -> dict[str, tuple[bool, bool, int]]:
        if hasattr(self.storage, "batch_get_replica_residency"):
            return self.storage.batch_get_replica_residency(keys)
        return {}

    def _capabilities_payload(self) -> dict[str, Any]:
        return {
            "ssd_prefetch": self._has_ssd_prefetch,
            "object_soft_pin": self._has_object_soft_pin,
            "replica_desc": self._has_replica_desc,
            "session_4519": self._has_session_4519,
            "max_ttl_ms": self.policy_table.max_ttl_ms,
            "max_prefetch_concurrency": self.prefetch_scheduler.max_concurrency,
            "max_prefetch_bps": self.prefetch_scheduler.max_prefetch_bps,
        }

    def _build_register_message(
        self, telemetry_snapshot: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        msg: dict[str, Any] = {
            "kind": "register",
            "backend": "linker",
            "workers": self.workers,
            "domain": self.domain,
            "actions": self.actions,
            "capabilities": self._capabilities_payload(),
        }
        if telemetry_snapshot is not None:
            msg["telemetry"] = telemetry_snapshot
        return msg

    def _enqueue_reply(self, op_id: str, update: dict[str, Any]) -> None:
        self._outbound.put({"kind": "reply", "id": op_id, "update": update})

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self.prefetch_scheduler.start()
        self._remove_thread = threading.Thread(
            target=self._remove_worker_loop,
            name="tokencache-hint-remover",
            daemon=True,
        )
        self._remove_thread.start()
        self._thread = threading.Thread(
            target=self._run,
            name="tokencache-hint-receiver",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "LinkerHintReceiver started: endpoint=%s workers=%s pool=%s layout_id=%s actions=%s",
            self.endpoint,
            self.workers,
            self.domain["pool"],
            self.domain["layout_id"],
            self.actions,
        )

    def close(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        self.prefetch_scheduler.stop(timeout_s=timeout_s)
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None
        if self._remove_thread is not None:
            try:
                self._remove_queue.put_nowait(None)
            except queue.Full:
                pass
            self._remove_thread.join(timeout=timeout_s)
            self._remove_thread = None
        if self._broadcaster is not None:
            self._broadcaster.close()
        stats = self.get_remove_stats()
        if stats["enqueued_batches"] > 0 or stats["dropped_batches"] > 0:
            logger.info("LinkerHintReceiver async remove stats: %s", stats)

    def get_remove_stats(self) -> dict[str, int]:
        with self._remove_stats_lock:
            return dict(self._remove_stats)

    def _enqueue_async_remove(self, obj_keys: list[str]) -> bool:
        if not obj_keys:
            return False
        if self._remove_thread is None or not self._remove_thread.is_alive():
            with self._remove_stats_lock:
                self._remove_stats["enqueued_batches"] += 1
                self._remove_stats["enqueued_keys"] += len(obj_keys)
            self._execute_chunked_remove(obj_keys)
            return True
        try:
            self._remove_queue.put_nowait(obj_keys)
        except queue.Full:
            with self._remove_stats_lock:
                self._remove_stats["dropped_batches"] += 1
                self._remove_stats["dropped_keys"] += len(obj_keys)
            logger.warning(
                "Async remove queue full (%d batches); dropping %d keys",
                self._max_pending_remove_batches,
                len(obj_keys),
            )
            return False
        with self._remove_stats_lock:
            self._remove_stats["enqueued_batches"] += 1
            self._remove_stats["enqueued_keys"] += len(obj_keys)
        return True

    def _remove_worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                obj_keys = self._remove_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if obj_keys is None:
                return
            self._execute_chunked_remove(obj_keys)

    def _execute_chunked_remove(self, obj_keys: list[str]) -> None:
        chunk_size = self._remove_chunk_keys
        completed_chunks = 0
        completed_keys = 0
        failed_chunks = 0
        for start in range(0, len(obj_keys), chunk_size):
            if self._stop.is_set():
                break
            chunk = obj_keys[start : start + chunk_size]
            try:
                # Non-forced remove safely respects active read leases.
                self.store.batch_remove(chunk, False)
                completed_chunks += 1
                completed_keys += len(chunk)
            except Exception:
                failed_chunks += 1
                logger.debug(
                    "batch_remove chunk (%d keys) on release_segment failed",
                    len(chunk),
                    exc_info=True,
                )
        with self._remove_stats_lock:
            self._remove_stats["completed_batches"] += 1
            self._remove_stats["completed_chunks"] += completed_chunks
            self._remove_stats["completed_keys"] += completed_keys
            self._remove_stats["failed_chunks"] += failed_chunks

    def _send_json(self, sock: Any, obj: dict[str, Any]) -> None:
        import zmq

        payload = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        if len(payload) > self.max_wire_bytes:
            logger.warning(
                "Dropping oversized outbound hint frame (%d > %d bytes)",
                len(payload),
                self.max_wire_bytes,
            )
            return
        sig = sign_frame(self._secret_bytes, self._peer_id, payload)
        try:
            sock.send_multipart([sig, payload], flags=zmq.NOBLOCK)
        except zmq.Again:
            logger.debug("ZMQ DEALER send buffer full; dropping frame")

    def _drain_outbound(self, sock: Any) -> None:
        while True:
            try:
                msg = self._outbound.get_nowait()
            except queue.Empty:
                return
            self._send_json(sock, msg)

    def _run(self) -> None:
        import zmq

        ctx = zmq.Context()
        sock = ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, self._peer_id)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVHWM, 1024)
        sock.setsockopt(zmq.SNDHWM, 1024)
        sock.connect(self.endpoint)

        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)

        next_register = 0.0
        next_telemetry = self._clock() + self.telemetry_interval_s

        try:
            while not self._stop.is_set():
                now = self._clock()
                if now >= next_register:
                    snap = self.telemetry.snapshot_and_reset_deltas(
                        est_bytes_per_object=self._est_object_bytes
                    )
                    self._send_json(sock, self._build_register_message(snap))
                    next_register = now + self.heartbeat_interval_s
                    next_telemetry = now + self.telemetry_interval_s
                elif now >= next_telemetry:
                    snap = self.telemetry.snapshot_and_reset_deltas(
                        est_bytes_per_object=self._est_object_bytes
                    )
                    self._send_json(
                        sock,
                        {
                            "kind": "telemetry",
                            "worker_url": self.primary_worker,
                            "telemetry": snap,
                        },
                    )
                    next_telemetry = now + self.telemetry_interval_s

                self._drain_outbound(sock)

                events = dict(poller.poll(timeout=10))
                if sock in events:
                    while True:
                        try:
                            frames = sock.recv_multipart(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if len(frames) != 2:
                            continue
                        sig, payload = frames
                        if len(payload) > self.max_wire_bytes:
                            continue
                        if not verify_frame(
                            self._secret_bytes, self._peer_id, sig, payload
                        ):
                            logger.warning("Rejected hint frame with invalid HMAC")
                            continue
                        try:
                            msg = json.loads(payload)
                        except (ValueError, TypeError):
                            logger.warning("Rejected malformed JSON hint frame")
                            continue
                        self.handle_delivery(msg)
                        self._drain_outbound(sock)
        finally:
            sock.close(linger=0)
            ctx.term()

    def _deadline_relative_s(self, deadline_ms: Any, default_s: float = 5.0) -> float:
        if deadline_ms is None:
            return default_s
        try:
            val = int(deadline_ms)
        except (TypeError, ValueError):
            return default_s
        if val <= 0:
            return 0.0
        if val >= _EPOCH_MS_THRESHOLD:
            return max(0.0, (val - self._wall_clock_ms()) / 1000.0)
        return val / 1000.0

    def handle_delivery(self, msg: dict[str, Any]) -> None:
        """Process one authenticated Router -> Linker Delivery message."""
        op_id = str(msg.get("id") or "")
        action = str(msg.get("action") or "")
        domain = msg.get("domain")
        if domain is not None and domain != self.domain:
            if op_id:
                self._enqueue_reply(
                    op_id,
                    {
                        "status": "unsupported",
                        "code": "domain_mismatch",
                        "submitted": 0,
                        "missing": 0,
                    },
                )
            return

        t0 = self._clock()
        try:
            if action in ("prefetch_segment", "prefetch"):
                self._handle_prefetch(msg, op_id)
            elif action == "cancel_prefetch":
                self._handle_cancel_prefetch(msg, op_id, t0)
            elif action == "tier_policy":
                self._handle_tier_policy(msg, op_id, t0)
            elif action == "release_segment":
                self._handle_release_segment(msg, op_id, t0)
            elif action == "recompute_advice":
                self._handle_recompute_advice(msg, op_id, t0)
            elif action == "pin":
                self._handle_legacy_pin(msg, op_id, t0)
            else:
                if op_id:
                    self._enqueue_reply(
                        op_id,
                        {
                            "status": "unsupported",
                            "code": f"unsupported_action:{action}",
                            "submitted": 0,
                            "missing": 0,
                        },
                    )
        except Exception as exc:
            logger.exception("Error handling hint action=%s id=%s", action, op_id)
            if op_id:
                self._enqueue_reply(
                    op_id,
                    {
                        "status": "failed",
                        "code": f"handler_error:{type(exc).__name__}",
                        "submitted": 0,
                        "missing": 0,
                        "elapsed_ms": int((self._clock() - t0) * 1000.0),
                    },
                )

    def _handle_prefetch(self, msg: dict[str, Any], op_id: str) -> None:
        pf = msg.get("prefetch") or {}
        pages = [str(p) for p in (msg.get("pages") or ())]
        session_id = str(msg.get("session_id") or "")
        segment_id = str(msg.get("segment_id") or "")
        max_objects = int(msg.get("max_objects") or 0)
        deadline_rel_s = self._deadline_relative_s(msg.get("deadline_ms"), default_s=5.0)
        priority_class = str(pf.get("priority_class") or "normal")
        priority_score = float(pf.get("priority_score") or 0.0)
        byte_budget = int(pf.get("byte_budget") or 0)
        cancelable = bool(pf.get("cancelable", True))
        cancel_token = str(
            pf.get("cancel_token") or msg.get("cancel_token") or op_id
        )

        self.prefetch_scheduler.submit(
            op_id=op_id,
            session_id=session_id,
            segment_id=segment_id,
            pages=pages,
            priority_class=priority_class,
            priority_score=priority_score,
            deadline_rel_s=deadline_rel_s,
            max_objects=max_objects,
            byte_budget=byte_budget,
            cancelable=cancelable,
            cancel_token=cancel_token,
        )

    def _handle_cancel_prefetch(
        self, msg: dict[str, Any], op_id: str, t0: float
    ) -> None:
        cancel_token = str(msg.get("cancel_token") or "")
        segment_id = str(msg.get("segment_id") or "")
        session_id = str(msg.get("session_id") or "")
        canceled_n = self.prefetch_scheduler.cancel(
            op_id=cancel_token,
            cancel_token=cancel_token,
            segment_id=segment_id,
            session_id=session_id if not cancel_token and not segment_id else "",
        )
        if op_id:
            self._enqueue_reply(
                op_id,
                {
                    "status": "cancelled",
                    "code": None,
                    "submitted": 0,
                    "missing": 0,
                    "affected_pages": canceled_n,
                    "elapsed_ms": int((self._clock() - t0) * 1000.0),
                },
            )

    def _handle_tier_policy(
        self, msg: dict[str, Any], op_id: str, t0: float
    ) -> None:
        tp = msg.get("tier_policy") or {}
        scope = str(tp.get("scope") or "segment")
        mode = str(tp.get("mode") or "normal")
        ttl_ms = tp.get("ttl_ms")
        priority_score = float(tp.get("priority_score") or 0.0)
        revision = int(tp.get("revision") or 0)
        reason = tp.get("reason")
        session_id = str(msg.get("session_id") or "")
        segment_id = str(msg.get("segment_id") or "")
        pages = [str(p) for p in (msg.get("pages") or ())]

        affected, err = self.policy_table.apply_tier_policy(
            scope=scope,
            mode=mode,
            ttl_ms=ttl_ms,
            session_id=session_id,
            segment_id=segment_id,
            pages=pages,
            priority_score=priority_score,
            revision=revision,
            reason=reason,
        )
        if err is not None:
            status = "skipped" if err == "stale_revision" else "failed"
            if op_id:
                self._enqueue_reply(
                    op_id,
                    {
                        "status": status,
                        "code": err,
                        "submitted": 0,
                        "missing": 0,
                        "affected_pages": 0,
                        "elapsed_ms": int((self._clock() - t0) * 1000.0),
                    },
                )
            return

        if self._broadcaster is not None:
            self._broadcaster.publish(
                {
                    "op": "tier_policy",
                    "scope": scope,
                    "mode": mode,
                    "ttl_ms": ttl_ms,
                    "session_id": session_id,
                    "segment_id": segment_id,
                    "pages": pages,
                    "priority_score": priority_score,
                    "revision": revision,
                    "reason": reason,
                }
            )

        # Best-effort store-side action for already-written objects.
        pinned_flag: bool | None = None
        if mode == "prefer_dram":
            pinned_flag = True
            if pages:
                bounded_ttl = min(
                    max(1, int(ttl_ms or DEFAULT_MAX_TTL_MS)),
                    self.policy_table.max_ttl_ms,
                )
                self._apply_existing_object_pin(pages, bounded_ttl)
        elif mode in ("deprioritize_l2", "normal"):
            pinned_flag = False
            if mode == "deprioritize_l2" and segment_id:
                self.prefetch_scheduler.cancel(segment_id=segment_id)
            if pages and hasattr(self.store, "batch_update_soft_pin"):
                self._apply_existing_object_pin(pages, 0)

        if op_id:
            self._enqueue_reply(
                op_id,
                {
                    "status": "completed",
                    "code": None,
                    "submitted": 0,
                    "missing": 0,
                    "pinned": pinned_flag,
                    "affected_pages": affected,
                    "elapsed_ms": int((self._clock() - t0) * 1000.0),
                },
            )

    def _apply_existing_object_pin(self, pages: list[str], ttl_ms: int) -> None:
        """Apply bounded soft-pin or DRAM LRU touch on already-stored objects."""
        pairs = expand_layout_keys(self.layout, pages)
        keys = [k for _, k in pairs]
        if not keys:
            return
        if hasattr(self.store, "batch_update_soft_pin"):
            try:
                self.store.batch_update_soft_pin(keys, [ttl_ms] * len(keys))
                return
            except Exception:
                logger.debug("batch_update_soft_pin failed", exc_info=True)
        # Fallback on Mooncake 0.3.14: non-prefetch exist probe refreshes DRAM LRU
        # for hot segments without triggering SSD reads.
        if ttl_ms > 0 and hasattr(self.store, "batch_is_exist"):
            try:
                self.store.batch_is_exist(keys)
            except Exception:
                logger.debug("DRAM LRU refresh probe failed", exc_info=True)

    def _handle_release_segment(
        self, msg: dict[str, Any], op_id: str, t0: float
    ) -> None:
        rel = msg.get("release") or {}
        cancel_inflight = bool(rel.get("cancel_inflight_prefetch", True))
        evict_from_store = bool(rel.get("evict_from_store", False))
        session_id = str(msg.get("session_id") or "")
        segment_id = str(msg.get("segment_id") or "")
        cancel_token = str(msg.get("cancel_token") or "")
        pages = [str(p) for p in (msg.get("pages") or ())]

        if cancel_inflight:
            self.prefetch_scheduler.cancel(
                cancel_token=cancel_token,
                segment_id=segment_id,
                session_id=session_id if not segment_id and not pages else "",
            )

        released_pages = self.policy_table.release_segment(
            session_id=session_id,
            segment_id=segment_id,
            pages=pages,
        )

        if self._broadcaster is not None:
            self._broadcaster.publish(
                {
                    "op": "release_segment",
                    "session_id": session_id,
                    "segment_id": segment_id,
                    "pages": pages,
                }
            )

        if released_pages:
            if hasattr(self.store, "batch_update_soft_pin"):
                self._apply_existing_object_pin(released_pages, 0)
            if evict_from_store and hasattr(self.store, "batch_remove"):
                obj_keys = [
                    k for _, k in expand_layout_keys(self.layout, released_pages)
                ]
                if obj_keys:
                    # Offload chunked batch_remove off the ZMQ DEALER receive loop
                    # so large session evictions never stall heartbeats or prefetches.
                    self._enqueue_async_remove(obj_keys)

        if op_id:
            self._enqueue_reply(
                op_id,
                {
                    "status": "completed",
                    "code": None,
                    "submitted": 0,
                    "missing": 0,
                    "pinned": False,
                    "affected_pages": len(released_pages),
                    "elapsed_ms": int((self._clock() - t0) * 1000.0),
                },
            )

    def _handle_recompute_advice(
        self, msg: dict[str, Any], op_id: str, t0: float
    ) -> None:
        rc = msg.get("recompute") or {}
        scope = str(rc.get("scope") or "worker_threshold")
        decision = str(rc.get("decision") or "skip_l3_read")
        ttl_ms = rc.get("ttl_ms")
        session_id = str(msg.get("session_id") or "")
        pages = [str(p) for p in (msg.get("pages") or ())]

        affected, err = self.policy_table.apply_recompute_advice(
            scope=scope,
            decision=decision,
            ttl_ms=ttl_ms,
            session_id=session_id,
            pages=pages,
            max_recompute_tokens=rc.get("max_recompute_tokens"),
            dram_only_from_token=rc.get("dram_only_from_token"),
            t_io_queue_ms=rc.get("t_io_queue_ms"),
            prefill_tok_per_sec=rc.get("prefill_tok_per_sec"),
        )
        if op_id:
            self._enqueue_reply(
                op_id,
                {
                    "status": "completed" if err is None else "failed",
                    "code": err,
                    "submitted": 0,
                    "missing": 0,
                    "affected_pages": affected,
                    "elapsed_ms": int((self._clock() - t0) * 1000.0),
                },
            )

    def _handle_legacy_pin(
        self, msg: dict[str, Any], op_id: str, t0: float
    ) -> None:
        """Backwards-compatible RFC #45189 exact `pin` handler (bounded TTL)."""
        session_id = str(msg.get("session_id") or "")
        pages = [str(p) for p in (msg.get("pages") or ())]
        deadlines_map = msg.get("deadlines") or {}
        now_ms = self._wall_clock_ms()

        max_until = 0
        has_deadlines = False
        for vals in deadlines_map.values():
            if vals:
                has_deadlines = True
                max_until = max(max_until, max(int(v) for v in vals))

        if has_deadlines and max_until == 0:
            # Legacy claim release (`claim.until = 0`).
            released = self.policy_table.release_segment(
                session_id=session_id, pages=pages
            )
            if self._broadcaster is not None:
                self._broadcaster.publish(
                    {"op": "release_segment", "session_id": session_id, "pages": pages}
                )
            if pages and hasattr(self.store, "batch_update_soft_pin"):
                self._apply_existing_object_pin(pages, 0)
            if op_id:
                self._enqueue_reply(
                    op_id,
                    {
                        "status": "completed",
                        "code": None,
                        "submitted": 0,
                        "missing": 0,
                        "pinned": False,
                        "affected_pages": len(released),
                        "elapsed_ms": int((self._clock() - t0) * 1000.0),
                    },
                )
            return

        if max_until > now_ms:
            ttl_ms = max_until - now_ms
        else:
            ttl_ms = int(self._deadline_relative_s(msg.get("deadline_ms"), 5.0) * 1000)

        affected, err = self.policy_table.apply_tier_policy(
            scope="segment",
            mode="prefer_dram",
            ttl_ms=max(1, ttl_ms),
            session_id=session_id,
            segment_id=f"legacy_pin:{session_id}",
            pages=pages,
        )
        if err is None:
            if self._broadcaster is not None:
                self._broadcaster.publish(
                    {
                        "op": "tier_policy",
                        "scope": "segment",
                        "mode": "prefer_dram",
                        "ttl_ms": max(1, ttl_ms),
                        "session_id": session_id,
                        "segment_id": f"legacy_pin:{session_id}",
                        "pages": pages,
                    }
                )
            if pages:
                self._apply_existing_object_pin(
                    pages, min(max(1, ttl_ms), self.policy_table.max_ttl_ms)
                )
        if op_id:
            self._enqueue_reply(
                op_id,
                {
                    "status": "completed" if err is None else "failed",
                    "code": err,
                    "submitted": 0,
                    "missing": 0,
                    "pinned": err is None,
                    "affected_pages": affected,
                    "elapsed_ms": int((self._clock() - t0) * 1000.0),
                },
            )
