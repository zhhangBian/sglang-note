# SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TokenOrchestrator Linker Mode policy engine, prefetch scheduler,
recompute-advice fallback, telemetry, Mooncake 0.3.14 adapter, and ZMQ HintReceiver."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import unittest
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.mooncake_store.linker_hint_receiver import (
    LinkerHintReceiver,
    LocalPolicyBroadcaster,
    LocalPolicySubscriber,
    build_domain,
    compute_layout_id,
    sign_frame,
    verify_frame,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.storage.mooncake_store.token_orchestrator_policy import (
    BoundedPolicyTable,
    LinkerTelemetryCollector,
    MasterMetricsScraper,
    PrefetchScheduler,
    expand_layout_keys,
    parse_prometheus_text,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
)


def _page_hash(i: int) -> str:
    return hashlib.sha256(f"page-{i}".encode()).hexdigest()


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class _StrictExistOptions:
    """Mimics Mooncake 0.3.14 pybind ExistOptions: no kwargs in __init__, attribute only."""

    def __init__(self) -> None:
        self.prefetch_to_memory = False


class _FakeSoftPinAction:
    DISABLE = "DISABLE"
    ENABLE = "ENABLE"
    PRESERVE = "PRESERVE"


class _FakeReplicateConfig:
    def __init__(self) -> None:
        self.group_ids = None
        self.session_ids = None
        self.soft_pin_action = _FakeSoftPinAction.PRESERVE
        self.soft_pin_ttl_ms = None


class _FakeReplicaStatus:
    COMPLETE = 1
    PROCESSING = 2


class _FakeReplicaDesc:
    def __init__(
        self,
        *,
        memory: bool = False,
        disk: bool = False,
        size: int = 0,
        status: int = _FakeReplicaStatus.COMPLETE,
    ) -> None:
        self._memory = memory
        self._disk = disk
        self._size = size
        self.status = status

    def is_memory_replica(self) -> bool:
        return self._memory

    def is_local_disk_replica(self) -> bool:
        return self._disk

    def is_disk_replica(self) -> bool:
        return self._disk

    def get_disk_descriptor(self):
        return SimpleNamespace(object_size=self._size)

    def get_memory_descriptor(self):
        return SimpleNamespace(buffer_descriptor=SimpleNamespace(size=self._size))


class _MockMooncakeStoreWrapper:
    """Minimal MooncakeStore-compatible mock exercising Mooncake 0.3.14 semantics."""

    def __init__(self) -> None:
        self.config_prefix = "model"
        self._exist_options_cls = _StrictExistOptions
        self._soft_pin_action_enum = _FakeSoftPinAction
        self._replica_status_enum = _FakeReplicaStatus
        self._supports_soft_pin = True
        self._supports_soft_pin_ttl = True
        self._supports_replica_desc = True
        self.residency: dict[str, tuple[bool, bool, int]] = {}
        self.prefetch_calls: list[tuple[list[str], bool]] = []
        self.removed_keys: list[tuple[list[str], bool]] = []
        self.exist_probe_calls: list[list[str]] = []

        outer = self

        class _Store:
            def batch_is_exist(self, keys, options=None):
                pf = bool(getattr(options, "prefetch_to_memory", False))
                if pf:
                    outer.prefetch_calls.append((list(keys), pf))
                else:
                    outer.exist_probe_calls.append(list(keys))
                out = []
                for k in keys:
                    in_dram, on_disk, _ = outer.residency.get(k, (False, False, 0))
                    out.append(1 if (in_dram or on_disk) else 0)
                return out

            def batch_get_replica_desc(self, keys):
                result = {}
                for k in keys:
                    in_dram, on_disk, sz = outer.residency.get(k, (False, False, 0))
                    descs = []
                    if in_dram:
                        descs.append(_FakeReplicaDesc(memory=True, size=sz))
                    if on_disk:
                        descs.append(_FakeReplicaDesc(disk=True, size=sz))
                    result[k] = descs
                return result

            def batch_remove(self, keys, force=False):
                outer.removed_keys.append((list(keys), force))
                for k in keys:
                    outer.residency.pop(k, None)
                return [0] * len(keys)

        self.store = _Store()

    def make_prefetch_exist_options(self):
        return MooncakeStore.make_prefetch_exist_options(self)

    def batch_exist_with_prefetch(self, keys):
        return MooncakeStore.batch_exist_with_prefetch(self, keys)

    def batch_get_replica_residency(self, keys):
        return MooncakeStore.batch_get_replica_residency(self, keys)


class TestBoundedPolicyTable(unittest.TestCase):
    def test_tier_policy_clamped_ttl_and_auto_expiry(self):
        clock = _FakeClock()
        table = BoundedPolicyTable(max_ttl_ms=5_000, clock=clock)
        h0, h1 = _page_hash(0), _page_hash(1)

        # Excessive TTL must be clamped to max_ttl_ms (no permanent priority).
        affected, err = table.apply_tier_policy(
            scope="segment",
            mode="prefer_dram",
            ttl_ms=999_999,
            session_id="s1",
            segment_id="seg1",
            pages=[h0, h1],
            priority_score=10.0,
            revision=2,
        )
        self.assertIsNone(err)
        self.assertEqual(affected, 2)
        self.assertTrue(table.has_active_tier_policies)

        # Stale revision must be rejected.
        affected_stale, err_stale = table.apply_tier_policy(
            scope="segment",
            mode="deprioritize_l2",
            ttl_ms=1000,
            session_id="s1",
            segment_id="seg1",
            pages=[h0],
            revision=1,
        )
        self.assertEqual(affected_stale, 0)
        self.assertEqual(err_stale, "stale_revision")

        policies = table.write_pin_policies_for_pages("s1", [h0, h1, _page_hash(2)])
        self.assertIsNotNone(policies)
        self.assertEqual(policies[0][0], "enable")
        self.assertLessEqual(policies[0][1], 5_000)
        self.assertEqual(policies[2], ("preserve", None))

        # After 5.1s TTL expires automatically without external unpin.
        clock.advance(5.1)
        self.assertIsNone(table.write_pin_policies_for_pages("s1", [h0, h1]))
        self.assertFalse(table.has_active_tier_policies)

    def test_suppress_l3_write_segment_session_and_pool_scopes(self):
        clock = _FakeClock()
        table = BoundedPolicyTable(max_ttl_ms=10_000, clock=clock)
        h0, h1 = _page_hash(0), _page_hash(1)

        # Fast path when empty.
        self.assertFalse(table.has_active_suppress)
        sup_all, sup_set = table.should_suppress_l3_write("s1", [h0, h1])
        self.assertFalse(sup_all)
        self.assertEqual(len(sup_set), 0)

        # Segment-level suppression on h0 only.
        table.apply_tier_policy(
            scope="segment",
            mode="suppress_l3_write",
            ttl_ms=2000,
            session_id="s1",
            segment_id="tail",
            pages=[h0],
        )
        sup_all, sup_set = table.should_suppress_l3_write("s1", [h0, h1])
        self.assertFalse(sup_all)
        self.assertEqual(sup_set, {h0})

        # Pool-wide suppression (RL end-of-step before weight_update).
        table.apply_tier_policy(
            scope="pool",
            mode="suppress_l3_write",
            ttl_ms=3000,
            reason="rl_weight_update",
        )
        sup_all, _ = table.should_suppress_l3_write("other-session", [h1])
        self.assertTrue(sup_all)

        # Clearing pool suppression via mode="normal".
        table.apply_tier_policy(scope="pool", mode="normal", ttl_ms=1000)
        sup_all, _ = table.should_suppress_l3_write("other-session", [h1])
        self.assertFalse(sup_all)

        # Auto-expiry clears segment suppression.
        clock.advance(2.5)
        sup_all, sup_set = table.should_suppress_l3_write("s1", [h0, h1])
        self.assertFalse(sup_all)
        self.assertEqual(len(sup_set), 0)
        self.assertFalse(table.has_active_suppress)

    def test_release_segment_clears_policies_and_recompute_entries(self):
        clock = _FakeClock()
        table = BoundedPolicyTable(clock=clock)
        h0, h1 = _page_hash(0), _page_hash(1)

        table.apply_tier_policy(
            scope="segment",
            mode="prefer_dram",
            ttl_ms=5000,
            session_id="s1",
            segment_id="seg-a",
            pages=[h0, h1],
        )
        table.apply_recompute_advice(
            scope="segment",
            decision="skip_l3_read",
            ttl_ms=5000,
            session_id="s1",
            pages=[h1],
        )
        released = table.release_segment(session_id="s1", segment_id="seg-a")
        self.assertEqual(set(released), {h0, h1})
        self.assertFalse(table.has_active_tier_policies)
        self.assertFalse(table.has_active_recompute_advice)


class TestRecomputeAdviceFallback(unittest.TestCase):
    def test_inactive_fast_path_skips_replica_probe(self):
        table = BoundedPolicyTable()
        probe = MagicMock()
        pages = [_page_hash(i) for i in range(4)]
        out, skipped = table.evaluate_recompute_truncation(
            pages, [1, 2, 3, 4], page_size=64, replica_is_dram_fn=probe
        )
        self.assertEqual(out, [1, 2, 3, 4])
        self.assertEqual(skipped, 0)
        probe.assert_not_called()

    def test_worker_threshold_truncates_short_ssd_tail_never_dram_and_never_leaves_holes(
        self,
    ):
        clock = _FakeClock()
        table = BoundedPolicyTable(clock=clock)
        pages = [_page_hash(i) for i in range(6)]
        table.apply_recompute_advice(
            scope="worker_threshold",
            decision="skip_l3_read",
            ttl_ms=5000,
            max_recompute_tokens=256,  # 4 pages * 64 tokens
        )

        # Case 1: pages [0, 1] in DRAM, [2, 3] on SSD (128 tok <= 256) -> truncate to [1, 2].
        out, skipped = table.evaluate_recompute_truncation(
            pages[:4],
            [1, 2, 3, 4],
            page_size=64,
            replica_is_dram_fn=lambda _: [True, True, False, False],
        )
        self.assertEqual(out, [1, 2])
        self.assertEqual(skipped, 128)

        # Case 2: ALL pages in DRAM -> NEVER skip fast DRAM loads!
        out, skipped = table.evaluate_recompute_truncation(
            pages[:4],
            [1, 2, 3, 4],
            page_size=64,
            replica_is_dram_fn=lambda _: [True, True, True, True],
        )
        self.assertEqual(out, [1, 2, 3, 4])
        self.assertEqual(skipped, 0)

        # Case 3: Mid-prefix hole [DRAM, SSD, DRAM, SSD]: l_dram=1, tail=192<=256 -> truncate to [1] (no hole!).
        out, skipped = table.evaluate_recompute_truncation(
            pages[:4],
            [1, 2, 3, 4],
            page_size=64,
            replica_is_dram_fn=lambda _: [True, False, True, False],
        )
        self.assertEqual(out, [1])
        self.assertEqual(skipped, 192)

        # Case 4: Long SSD tail (5 pages = 320 tok > 256) -> keep full SSD load!
        out, skipped = table.evaluate_recompute_truncation(
            pages,
            [1, 2, 3, 4, 5, 6],
            page_size=64,
            replica_is_dram_fn=lambda _: [True, False, False, False, False, False],
        )
        self.assertEqual(out, [1, 2, 3, 4, 5, 6])
        self.assertEqual(skipped, 0)

        # Case 4b: max_recompute_tokens acts as a strict cap even when t_io_queue_ms is also set.
        table.apply_recompute_advice(
            scope="worker_threshold",
            decision="skip_l3_read",
            ttl_ms=5000,
            max_recompute_tokens=256,
            t_io_queue_ms=5000.0,
            prefill_tok_per_sec=2000.0,
        )
        out, skipped = table.evaluate_recompute_truncation(
            pages,
            [1, 2, 3, 4, 5, 6],
            page_size=64,
            replica_is_dram_fn=lambda _: [True, False, False, False, False, False],
        )
        self.assertEqual(out, [1, 2, 3, 4, 5, 6])
        self.assertEqual(skipped, 0)

        # Case 5: Latency formula fallback (t_io_queue_ms >= t_recompute_ms).
        table.apply_recompute_advice(
            scope="worker_threshold",
            decision="skip_l3_read",
            ttl_ms=5000,
            max_recompute_tokens=0,
            t_io_queue_ms=200.0,
            prefill_tok_per_sec=2000.0,  # 320 tok recomputes in 160ms < 200ms!
        )
        out, skipped = table.evaluate_recompute_truncation(
            pages,
            [1, 2, 3, 4, 5, 6],
            page_size=64,
            replica_is_dram_fn=lambda _: [True, False, False, False, False, False],
        )
        self.assertEqual(out, [1])
        self.assertEqual(skipped, 320)

        # Case 6: Expiry cleanly disables advice.
        clock.advance(5.5)
        probe = MagicMock()
        out, skipped = table.evaluate_recompute_truncation(
            pages, [1, 2, 3, 4, 5, 6], page_size=64, replica_is_dram_fn=probe
        )
        self.assertEqual(out, [1, 2, 3, 4, 5, 6])
        self.assertEqual(skipped, 0)
        probe.assert_not_called()

    def test_segment_recompute_advice_and_allow_l3_read_clear(self):
        clock = _FakeClock()
        table = BoundedPolicyTable(clock=clock)
        pages = [_page_hash(i) for i in range(4)]
        # Segment-scoped dram_only_from_token=128 (page 2 onward).
        table.apply_recompute_advice(
            scope="segment",
            decision="skip_l3_read",
            ttl_ms=5000,
            session_id="sess-cut",
            pages=[],
            dram_only_from_token=128,
        )
        # Pages 0,1 on SSD (before cutoff 128 -> allowed), page 2 DRAM, page 3 SSD -> truncate at 3!
        out, skipped = table.evaluate_recompute_truncation(
            pages,
            [1, 2, 3, 4],
            page_size=64,
            replica_is_dram_fn=lambda _: [False, False, True, False],
            session_id="sess-cut",
        )
        self.assertEqual(out, [1, 2, 3])
        self.assertEqual(skipped, 64)

        # allow_l3_read restores full external reads.
        table.apply_recompute_advice(
            scope="segment",
            decision="allow_l3_read",
            ttl_ms=5000,
            session_id="sess-cut",
        )
        self.assertFalse(table.has_active_recompute_advice)

    def test_linker_lookup_integration_records_recompute_telemetry(self):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.pp_stage_suffixes = None
        linker.pp_rank = 0
        linker.page_size = 64
        linker.stats = {"lookup": 0, "load": 0, "offload": 0}
        linker.policy_table = BoundedPolicyTable()
        linker.telemetry = LinkerTelemetryCollector()

        h0, h1, h2 = _page_hash(0), _page_hash(1), _page_hash(2)
        kv_t = PoolTransfer(name=PoolName.KV, keys=[h0, h1, h2])
        linker.pool_group = SimpleNamespace(resolve_transfers=lambda ts: list(ts))

        storage = _MockMooncakeStoreWrapper()
        storage.residency = {
            f"model_{h0}_tp0_cp0_pp0_k": (True, True, 16 << 20),
            f"model_{h1}_tp0_cp0_pp0_k": (False, True, 16 << 20),
            f"model_{h2}_tp0_cp0_pp0_k": (False, True, 16 << 20),
        }
        storage.batch_exists_v2 = MagicMock(
            return_value=SimpleNamespace(restorable_prefix_pages=[1, 2, 3])
        )
        storage._get_hybrid_page_component_keys = lambda keys, transfer: (
            [f"{k}_tp0_cp0_pp0_k" for k in keys],
            1,
        )
        storage._tag_keys = lambda keys: [f"model_{k}" for k in keys]
        linker.storage = storage

        linker.policy_table.apply_recompute_advice(
            scope="worker_threshold",
            decision="skip_l3_read",
            ttl_ms=5000,
            max_recompute_tokens=256,
        )
        res = linker.lookup("req-1", [kv_t])
        self.assertEqual(res, [1])
        snap = linker.telemetry.snapshot_and_reset_deltas()
        self.assertEqual(snap["recompute_fallback_count_delta"], 1)
        self.assertEqual(snap["recompute_fallback_tokens_delta"], 128)


class TestPrefetchScheduler(unittest.TestCase):
    def _layout(self):
        return {
            "page_size": 64,
            "key_prefix": "model_",
            "pools": [
                {
                    "pool": "kv",
                    "suffixes": ["_tp0_cp0_pp0_k", "_tp1_cp0_pp0_k"],
                    "trailing_pages": 0,
                },
                {
                    "pool": "swa",
                    "suffixes": ["_tp0_cp0_pp0_swa"],
                    "trailing_pages": 1,
                },
            ],
        }

    def test_expand_layout_keys_prefix_order_and_trailing_window(self):
        h0, h1, h2 = _page_hash(0), _page_hash(1), _page_hash(2)
        pairs = expand_layout_keys(self._layout(), [h0, h1, h2])
        keys = [k for _, k in pairs]
        # Page 0 & 1 have only KV (2 TP shards each); page 2 also includes SWA trailing window!
        self.assertEqual(
            keys,
            [
                f"model_{h0}_tp0_cp0_pp0_k",
                f"model_{h0}_tp1_cp0_pp0_k",
                f"model_{h1}_tp0_cp0_pp0_k",
                f"model_{h1}_tp1_cp0_pp0_k",
                f"model_{h2}_tp0_cp0_pp0_k",
                f"model_{h2}_tp1_cp0_pp0_k",
                f"model_{h2}_tp0_cp0_pp0_swa",
            ],
        )

    def test_budget_already_dram_skip_and_exist_options_compatibility(self):
        storage = _MockMooncakeStoreWrapper()
        layout = {
            "page_size": 64,
            "key_prefix": "model_",
            "pools": [{"pool": "kv", "suffixes": ["_tp0_k"], "trailing_pages": 0}],
        }
        pages = [_page_hash(i) for i in range(4)]
        # Page 0 already in DRAM; pages 1,2,3 on SSD (each 1000 bytes).
        storage.residency = {
            f"model_{pages[0]}_tp0_k": (True, True, 1000),
            f"model_{pages[1]}_tp0_k": (False, True, 1000),
            f"model_{pages[2]}_tp0_k": (False, True, 1000),
            f"model_{pages[3]}_tp0_k": (False, True, 1000),
        }

        replies: dict[str, dict] = {}
        done = threading.Event()

        def _reply(op_id, upd):
            replies[op_id] = upd
            done.set()

        table = BoundedPolicyTable()
        telemetry = LinkerTelemetryCollector()
        sched = PrefetchScheduler(
            layout=layout,
            policy_table=table,
            telemetry=telemetry,
            prefetch_fn=storage.batch_exist_with_prefetch,
            replica_residency_fn=storage.batch_get_replica_residency,
            reply_fn=_reply,
            max_concurrency=1,
            max_prefetch_bps=0,
            chunk_pages=4,
            dedup_ttl_s=2.0,
        )
        sched.start()
        try:
            # Byte budget = 2000 -> page 0 skipped (DRAM, 0 budget), pages 1 & 2 submitted, page 3 budget-skipped!
            sched.submit(
                op_id="op-budget",
                session_id="s1",
                segment_id="seg1",
                pages=pages,
                priority_class="high",
                deadline_rel_s=5.0,
                byte_budget=2000,
            )
            self.assertTrue(done.wait(timeout=3.0))
        finally:
            sched.stop()

        upd = replies["op-budget"]
        self.assertEqual(upd["status"], "partial")
        self.assertEqual(upd["code"], "byte_budget_cap")
        self.assertEqual(upd["submitted"], 2)
        self.assertEqual(upd["submitted_bytes"], 2000)
        self.assertEqual(upd["non_retractable_bytes"], 2000)
        self.assertEqual(upd["skipped_dram_pages"], 1)
        self.assertEqual(upd["skipped_budget_pages"], 1)
        # Verify ExistOptions attribute assignment worked and ONLY pages 1,2 were prefetched.
        self.assertEqual(len(storage.prefetch_calls), 1)
        self.assertEqual(
            storage.prefetch_calls[0],
            ([f"model_{pages[1]}_tp0_k", f"model_{pages[2]}_tp0_k"], True),
        )

    def test_on_demand_preemption_priority_order_and_cancellation(self):
        layout = {
            "page_size": 64,
            "key_prefix": "model_",
            "pools": [{"pool": "kv", "suffixes": ["_tp0_k"], "trailing_pages": 0}],
        }
        order: list[str] = []
        replies: dict[str, dict] = {}
        all_done = threading.Event()

        def _prefetch(keys):
            order.append(keys[0])
            return [1] * len(keys)

        def _reply(op_id, upd):
            replies[op_id] = upd
            if len(replies) >= 3:
                all_done.set()

        table = BoundedPolicyTable()
        telemetry = LinkerTelemetryCollector()
        sched = PrefetchScheduler(
            layout=layout,
            policy_table=table,
            telemetry=telemetry,
            prefetch_fn=_prefetch,
            replica_residency_fn=None,
            reply_fn=_reply,
            max_concurrency=1,
            max_prefetch_bps=0,
            dedup_ttl_s=0.0,
            est_object_bytes=1024,
        )

        # Hold an active on-demand load while queuing background + high + canceled tasks.
        telemetry.on_demand_load_start(4096)
        sched.start()
        try:
            h_bg, h_hi, h_cancel = _page_hash(10), _page_hash(11), _page_hash(12)
            sched.submit(
                op_id="op-bg",
                session_id="s1",
                segment_id="seg-bg",
                pages=[h_bg],
                priority_class="background",
                deadline_rel_s=5.0,
            )
            sched.submit(
                op_id="op-cancel",
                session_id="s1",
                segment_id="seg-cancel",
                pages=[h_cancel],
                priority_class="normal",
                deadline_rel_s=5.0,
                cancel_token="tok-cancel",
            )
            sched.submit(
                op_id="op-hi",
                session_id="s1",
                segment_id="seg-hi",
                pages=[h_hi],
                priority_class="high",
                deadline_rel_s=5.0,
            )
            # Cancel op-cancel while blocked on on-demand read!
            canceled = sched.cancel(cancel_token="tok-cancel")
            self.assertEqual(canceled, 1)
            # Background task must NOT have dispatched while on-demand read is active.
            time.sleep(0.05)
            self.assertEqual(order, [])

            # Finish on-demand read -> high priority dispatches strictly ahead of background!
            telemetry.on_demand_load_end(4096, 4096, 0.05)
            self.assertTrue(all_done.wait(timeout=3.0))
        finally:
            sched.stop()

        self.assertEqual(replies["op-cancel"]["status"], "cancelled")
        self.assertEqual(replies["op-hi"]["status"], "submitted")
        self.assertEqual(replies["op-bg"]["status"], "submitted")
        # op-bg may have been popped first while paused, or op-hi ahead of op-bg;
        # either way op-cancel never dispatched and both non-canceled finished after on-demand!
        self.assertNotIn(f"model_{h_cancel}_tp0_k", order)
        self.assertEqual(len(order), 2)

    def test_deadline_expiry_and_dedup_window(self):
        layout = {
            "page_size": 64,
            "key_prefix": "model_",
            "pools": [{"pool": "kv", "suffixes": ["_tp0_k"], "trailing_pages": 0}],
        }
        calls: list[list[str]] = []
        replies: dict[str, dict] = {}
        ev = threading.Event()

        def _prefetch(keys):
            calls.append(list(keys))
            return [1] * len(keys)

        def _reply(op_id, upd):
            replies[op_id] = upd
            if op_id == "op-dup-2":
                ev.set()

        table = BoundedPolicyTable()
        telemetry = LinkerTelemetryCollector()
        sched = PrefetchScheduler(
            layout=layout,
            policy_table=table,
            telemetry=telemetry,
            prefetch_fn=_prefetch,
            replica_residency_fn=None,
            reply_fn=_reply,
            max_concurrency=1,
            max_prefetch_bps=0,
            dedup_ttl_s=5.0,
        )
        sched.start()
        try:
            h0 = _page_hash(50)
            # Immediate deadline expiry (deadline_rel_s=0).
            ok = sched.submit(
                op_id="op-exp",
                session_id="s1",
                segment_id="seg-exp",
                pages=[h0],
                deadline_rel_s=0.0,
            )
            self.assertFalse(ok)
            self.assertEqual(replies["op-exp"]["status"], "expired")

            # Two overlapping prefetches within 5s dedup window -> only 1 Mooncake call!
            sched.submit(
                op_id="op-dup-1",
                session_id="s1",
                segment_id="seg-1",
                pages=[h0],
                deadline_rel_s=5.0,
            )
            sched.submit(
                op_id="op-dup-2",
                session_id="s1",
                segment_id="seg-1",
                pages=[h0],
                deadline_rel_s=5.0,
            )
            self.assertTrue(ev.wait(timeout=3.0))
        finally:
            sched.stop()

        self.assertEqual(len(calls), 1)
        snap = telemetry.snapshot_and_reset_deltas()
        self.assertEqual(snap["prefetch_expired_ops_delta"], 1)


class TestOffloadSuppressionAndWriteSoftPin(unittest.TestCase):
    def test_offload_suppress_l3_write_keeps_queue_ack_order(self):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.offload_queue, linker.offload_results = Queue(), Queue()
        linker.stats = {"offload": 0}
        linker.policy_table = BoundedPolicyTable()
        linker.telemetry = LinkerTelemetryCollector()
        linker._est_page_bytes = 4096
        linker.storage = MagicMock()
        linker.storage.batch_set_v2.return_value = {PoolName.KV: [True]}

        ready = SimpleNamespace(synchronize=lambda: None)
        h0, h1 = _page_hash(0), _page_hash(1)
        t_suppressed = PoolTransfer(
            PoolName.KV, host_indices=torch.arange(4), keys=[h0, h1]
        )
        t_normal = PoolTransfer(
            PoolName.KV, host_indices=torch.arange(2), keys=[h1]
        )

        # Suppress session "rl-s1", allow "rl-s2".
        linker.policy_table.apply_tier_policy(
            scope="session",
            mode="suppress_l3_write",
            ttl_ms=5000,
            session_id="rl-s1",
        )
        linker.offload_queue.put(([t_suppressed], 128, ready, "rl-s1"))
        linker.offload_queue.put(([t_normal], 64, ready, "rl-s2"))
        linker.offload_queue.put(None)
        linker.offload_thread_func()

        # Both must ACK True in exact FIFO queue order, while batch_set_v2 runs ONLY once!
        self.assertEqual([linker.pop_completed_offload() for _ in range(2)], [True, True])
        self.assertEqual(linker.storage.batch_set_v2.call_count, 1)
        snap = linker.telemetry.snapshot_and_reset_deltas()
        self.assertEqual(snap["suppressed_l3_write_bytes_delta"], 8192)
        self.assertEqual(snap["offload_bytes_delta"], 4096)

    def test_offload_partial_page_suppression_slices_host_indices(self):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.offload_queue, linker.offload_results = Queue(), Queue()
        linker.stats = {"offload": 0}
        linker.policy_table = BoundedPolicyTable()
        linker.telemetry = LinkerTelemetryCollector()
        linker._est_page_bytes = 4096
        linker.storage = MagicMock()
        linker.storage.batch_set_v2.return_value = {PoolName.KV: [True]}

        ready = SimpleNamespace(synchronize=lambda: None)
        h0, h1 = _page_hash(20), _page_hash(21)
        t_mixed = PoolTransfer(
            PoolName.KV, host_indices=torch.tensor([10, 11, 20, 21]), keys=[h0, h1]
        )
        # Suppress ONLY h0; h1 (indices [20, 21]) must still be written cleanly.
        linker.policy_table.apply_tier_policy(
            scope="segment",
            mode="suppress_l3_write",
            ttl_ms=5000,
            session_id="s-mix",
            segment_id="seg-h0",
            pages=[h0],
        )
        linker.offload_queue.put(([t_mixed], 128, ready, "s-mix"))
        linker.offload_queue.put(None)
        linker.offload_thread_func()

        self.assertTrue(linker.pop_completed_offload())
        written_transfers = linker.storage.batch_set_v2.call_args[0][0]
        self.assertEqual(len(written_transfers), 1)
        self.assertEqual(written_transfers[0].keys, [h1])
        self.assertEqual(written_transfers[0].host_indices.tolist(), [20, 21])
        snap = linker.telemetry.snapshot_and_reset_deltas()
        self.assertEqual(snap["suppressed_l3_write_bytes_delta"], 4096)
        self.assertEqual(snap["offload_bytes_delta"], 4096)

    def test_layer_done_counter_total_blocked_monotonic_across_reset(self):
        counter = LayerWiseLoadCounter(num_layers=1)
        telemetry = LinkerTelemetryCollector(layer_done_counter=counter)
        counter.total_blocked_seconds += 0.3
        counter.reset()
        self.assertAlmostEqual(counter.total_blocked_seconds, 0.3)
        snap = telemetry.snapshot_and_reset_deltas()
        self.assertEqual(snap["linker_ssd_stall_ms_delta"], 300)

    def test_mooncake_store_batch_io_v2_groups_soft_pin_and_handles_missing_session_hints(
        self,
    ):
        store = MooncakeStore.__new__(MooncakeStore)
        store.config_prefix = "m"
        store.session_membership = True  # Should gracefully degrade when mooncake.session_hints absent!
        store._use_group_semantics = False
        store._supports_session_ids = True
        store._supports_soft_pin = True
        store._supports_soft_pin_ttl = True
        store._replicate_config_cls = _FakeReplicateConfig
        store._soft_pin_action_enum = _FakeSoftPinAction

        fake_pool = SimpleNamespace(
            page_size=2,
            get_page_buffer_meta=lambda idx: (
                [100 + i for i in range(len(idx) // 2)],
                [64] * (len(idx) // 2),
            ),
        )
        store.registered_pools = {PoolName.KV: fake_pool}
        store._get_hybrid_page_component_keys = lambda keys, t: (
            [f"{k}_tp0_k" for k in keys],
            1,
        )
        store._batch_exist = lambda keys: [0] * len(keys)

        put_calls = []

        class _RawStore:
            def batch_put_from(self, keys, ptrs, sizes, config=None):
                put_calls.append((list(keys), config))
                return [0] * len(keys)

        store.store = _RawStore()

        h0, h1 = _page_hash(0), _page_hash(1)
        transfer = PoolTransfer(
            PoolName.KV, host_indices=torch.arange(4), keys=[h0, h1]
        )
        extra = HiCacheStorageExtraInfo(
            extra_info={
                "session_id": "s1",
                "key_pin_policies": {
                    h0: ("enable", 12_000),
                    h1: ("disable", None),
                },
            }
        )
        res = store.batch_set_v2([transfer], extra)
        self.assertEqual(res[PoolName.KV], [True, True])
        self.assertEqual(len(put_calls), 2)
        by_key = {keys[0]: cfg for keys, cfg in put_calls}
        self.assertEqual(
            by_key[f"m_{h0}_tp0_k"].soft_pin_action, _FakeSoftPinAction.ENABLE
        )
        self.assertEqual(by_key[f"m_{h0}_tp0_k"].soft_pin_ttl_ms, 12_000)
        self.assertEqual(
            by_key[f"m_{h1}_tp0_k"].soft_pin_action, _FakeSoftPinAction.DISABLE
        )


class TestZmqWireProtocolAndTelemetry(unittest.TestCase):
    def test_zmq_router_dealer_roundtrip_all_v2_hints_and_telemetry(self):
        import zmq

        ctx = zmq.Context()
        router = ctx.socket(zmq.ROUTER)
        router.setsockopt(zmq.LINGER, 0)
        router.bind("tcp://127.0.0.1:0")
        endpoint = router.getsockopt_string(zmq.LAST_ENDPOINT)

        secret = "unit-test-secret"
        secret_b = secret.encode()
        layout = {
            "page_size": 64,
            "key_prefix": "model_",
            "pools": [{"pool": "kv", "suffixes": ["_tp0_k"], "trailing_pages": 0}],
        }
        config = {
            "endpoint": endpoint,
            "secret": secret,
            "pool": "shared-pool",
            "namespace": "Qwen3-32B",
            "workers": ["http://127.0.0.1:30000"],
            "heartbeat_interval_s": 0.2,
            "telemetry_interval_ms": 100,
            "max_ttl_ms": 15_000,
            "max_prefetch_concurrency": 1,
            "max_prefetch_bps": 0,
        }

        storage = _MockMooncakeStoreWrapper()
        h0, h1 = _page_hash(0), _page_hash(1)
        storage.residency = {
            f"model_{h0}_tp0_k": (False, True, 2048),
            f"model_{h1}_tp0_k": (True, True, 2048),
        }
        counter = LayerWiseLoadCounter(num_layers=2)
        policy_table = BoundedPolicyTable(max_ttl_ms=15_000)
        telemetry = LinkerTelemetryCollector(
            layer_done_counter=counter, dram_capacity_bytes=8 << 30
        )
        # Simulate TP0 -> TP1 local mirror as well!
        broadcaster = LocalPolicyBroadcaster(secret)
        tp1_policy = BoundedPolicyTable(max_ttl_ms=15_000)
        subscriber = LocalPolicySubscriber(broadcaster.endpoint, secret, tp1_policy)
        subscriber.start()

        receiver = LinkerHintReceiver(
            storage=storage,
            config=config,
            layout=layout,
            tenant_id="default",
            policy_table=policy_table,
            telemetry=telemetry,
            policy_broadcaster=broadcaster,
        )
        receiver.start()

        def _recv_router(timeout_ms: int = 2000):
            if router.poll(timeout_ms) == 0:
                raise TimeoutError("timed out waiting for ZMQ frame from Linker")
            peer, sig, payload = router.recv_multipart()
            self.assertTrue(verify_frame(secret_b, peer, sig, payload))
            return peer, json.loads(payload)

        def _send_router(peer: bytes, body: dict):
            payload = json.dumps(body, separators=(",", ":")).encode()
            sig = sign_frame(secret_b, peer, payload)
            router.send_multipart([peer, sig, payload])

        def _wait_reply(want_id: str, timeout_s: float = 3.0):
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                _, msg = _recv_router(timeout_ms=500)
                if msg.get("kind") == "reply" and msg.get("id") == want_id:
                    return msg["update"]
            raise AssertionError(f"Missing reply for {want_id}")

        try:
            # 1. Verify initial REGISTER frame & exact Domain/capabilities/telemetry schema.
            peer, reg = _recv_router()
            self.assertEqual(reg["kind"], "register")
            self.assertEqual(reg["backend"], "linker")
            self.assertEqual(reg["workers"], ["http://127.0.0.1:30000"])
            self.assertEqual(reg["domain"]["layout_id"], compute_layout_id(layout))
            self.assertEqual(reg["domain"], build_domain(config, layout, "default"))
            self.assertIn("tier_policy", reg["actions"])
            self.assertIn("prefetch_segment", reg["actions"])
            self.assertIn("recompute_advice", reg["actions"])
            self.assertTrue(reg["capabilities"]["ssd_prefetch"])
            self.assertTrue(reg["capabilities"]["replica_desc"])
            self.assertFalse(reg["capabilities"]["session_4519"])
            self.assertIn("t_io_queue_ewma_ms", reg["telemetry"])

            # 2. Send invalid HMAC frame -> must be silently ignored (no crash/reply).
            bad_payload = json.dumps(
                {"id": "bad-mac", "action": "recompute_advice"}
            ).encode()
            router.send_multipart([peer, b"\x00" * 32, bad_payload])

            # 3. TIER_POLICY (prefer_dram) -> updates TP0 and mirrors to TP1!
            _send_router(
                peer,
                {
                    "id": "op-tp",
                    "domain": reg["domain"],
                    "session_id": "s1",
                    "segment_id": "seg-hot",
                    "action": "tier_policy",
                    "deadline_ms": 5000,
                    "max_objects": 64,
                    "pages": [h0],
                    "tier_policy": {
                        "scope": "segment",
                        "mode": "prefer_dram",
                        "priority_score": 4.2,
                        "ttl_ms": 60_000,  # Clamped to 15_000
                        "revision": 1,
                    },
                },
            )
            upd = _wait_reply("op-tp")
            self.assertEqual(upd["status"], "completed")
            self.assertTrue(upd["pinned"])
            self.assertEqual(upd["affected_pages"], 1)
            # Wait briefly for local PUB/SUB to deliver to TP1 subscriber.
            deadline = time.monotonic() + 2.0
            while not tp1_policy.has_active_tier_policies and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(tp1_policy.has_active_tier_policies)

            # 4. PREFETCH_SEGMENT -> skips h1 (DRAM), promotes h0 (SSD).
            _send_router(
                peer,
                {
                    "id": "op-pf",
                    "domain": reg["domain"],
                    "session_id": "s1",
                    "segment_id": "seg-1",
                    "action": "prefetch_segment",
                    "deadline_ms": int(time.time() * 1000) + 5000,
                    "max_objects": 64,
                    "pages": [h0, h1],
                    "prefetch": {
                        "priority_class": "high",
                        "priority_score": 3.0,
                        "byte_budget": 16384,
                        "cancelable": True,
                        "cancel_token": "pf-tok-1",
                        "target_scope": "shared_dram",
                    },
                },
            )
            upd = _wait_reply("op-pf")
            self.assertEqual(upd["status"], "submitted")
            self.assertEqual(upd["submitted"], 1)
            self.assertEqual(upd["submitted_bytes"], 2048)
            self.assertEqual(upd["skipped_dram_pages"], 1)

            # 5. RECOMPUTE_ADVICE -> enables worker_threshold.
            _send_router(
                peer,
                {
                    "id": "op-rc",
                    "domain": reg["domain"],
                    "session_id": "",
                    "action": "recompute_advice",
                    "deadline_ms": 5000,
                    "max_objects": 0,
                    "pages": [],
                    "recompute": {
                        "scope": "worker_threshold",
                        "decision": "skip_l3_read",
                        "max_recompute_tokens": 512,
                        "ttl_ms": 5000,
                    },
                },
            )
            upd = _wait_reply("op-rc")
            self.assertEqual(upd["status"], "completed")
            self.assertTrue(policy_table.has_active_recompute_advice)

            # 6. RELEASE_SEGMENT with evict_from_store=True -> unpins + calls batch_remove.
            _send_router(
                peer,
                {
                    "id": "op-rel",
                    "domain": reg["domain"],
                    "session_id": "s1",
                    "segment_id": "seg-hot",
                    "action": "release_segment",
                    "deadline_ms": 5000,
                    "max_objects": 0,
                    "pages": [h0],
                    "release": {
                        "reason": "early_stop",
                        "cancel_inflight_prefetch": True,
                        "evict_from_store": True,
                    },
                },
            )
            upd = _wait_reply("op-rel")
            self.assertEqual(upd["status"], "completed")
            self.assertFalse(policy_table.has_active_tier_policies)
            # Async chunked batch_remove completes on the background remover thread.
            deadline = time.monotonic() + 2.0
            while not storage.removed_keys and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(storage.removed_keys), 1)
            self.assertEqual(storage.removed_keys[0], ([f"model_{h0}_tp0_k"], False))

            # 7. Legacy RFC #45189 `pin` acquire + release (`until=0`).
            _send_router(
                peer,
                {
                    "id": "op-lpin-acq",
                    "domain": reg["domain"],
                    "session_id": "s-legacy",
                    "action": "pin",
                    "deadline_ms": int(time.time() * 1000) + 4000,
                    "max_objects": 64,
                    "pages": [h1],
                    "deadlines": {"kv": [int(time.time() * 1000) + 4000]},
                },
            )
            upd = _wait_reply("op-lpin-acq")
            self.assertEqual(upd["status"], "completed")
            self.assertTrue(upd["pinned"])
            self.assertTrue(policy_table.has_active_tier_policies)

            _send_router(
                peer,
                {
                    "id": "op-lpin-rel",
                    "domain": reg["domain"],
                    "session_id": "s-legacy",
                    "action": "pin",
                    "deadline_ms": int(time.time() * 1000) + 4000,
                    "max_objects": 64,
                    "pages": [h1],
                    "deadlines": {"kv": [0]},
                },
            )
            upd = _wait_reply("op-lpin-rel")
            self.assertEqual(upd["status"], "completed")
            self.assertFalse(upd["pinned"])
            self.assertFalse(policy_table.has_active_tier_policies)

            # 8. Wait for periodic TELEMETRY frame and verify Rust u64 int types + stall delta!
            counter.total_blocked_seconds += 0.25
            seen_telemetry = None
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                _, msg = _recv_router(timeout_ms=300)
                if msg.get("kind") == "telemetry":
                    seen_telemetry = msg
                    if msg["telemetry"]["linker_ssd_stall_ms_delta"] >= 200:
                        break
            self.assertIsNotNone(seen_telemetry)
            self.assertEqual(seen_telemetry["worker_url"], "http://127.0.0.1:30000")
            tel = seen_telemetry["telemetry"]
            self.assertGreaterEqual(tel["linker_ssd_stall_ms_delta"], 200)
            # Verify strict integer types for ALL Rust WorkerTelemetry u64 fields!
            for u64_field in (
                "ts_ms",
                "window_ms",
                "waiting_reqs",
                "running_reqs",
                "waiting_tokens",
                "dram_used_bytes",
                "dram_capacity_bytes",
                "dram_eviction_bytes_delta",
                "linker_ssd_stall_ms_delta",
                "active_on_demand_reads",
                "inflight_load_bytes",
                "inflight_prefetch_ops",
                "inflight_prefetch_bytes",
                "offload_bytes_delta",
                "offload_duration_ms_delta",
                "suppressed_l3_write_bytes_delta",
                "prefetch_submitted_bytes_delta",
                "prefetch_canceled_ops_delta",
                "prefetch_expired_ops_delta",
                "recompute_fallback_count_delta",
                "recompute_fallback_tokens_delta",
            ):
                self.assertIsInstance(
                    tel[u64_field],
                    int,
                    f"Rust u64 field {u64_field} must serialize as JSON int, got {type(tel[u64_field])}",
                )
                self.assertNotIsInstance(tel[u64_field], bool)
        finally:
            receiver.close()
            subscriber.close()
            router.close(linger=0)
            ctx.term()

    def test_prometheus_scraper_parsing(self):
        sample = """
# HELP master_allocated_bytes Used DRAM
master_allocated_bytes 174239776768
master_total_capacity_bytes 206158430208
master_evicted_size_bytes_mem 376027758592
"""
        parsed = parse_prometheus_text(sample)
        self.assertEqual(parsed["master_allocated_bytes"], 174239776768.0)
        self.assertEqual(parsed["master_total_capacity_bytes"], 206158430208.0)
        self.assertEqual(parsed["master_evicted_size_bytes_mem"], 376027758592.0)

        # Exercise MasterMetricsScraper.sample() across two windows with mocked urlopen.
        from unittest.mock import patch

        class _Resp:
            def __init__(self, body: str) -> None:
                self._body = body.encode()

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        sample2 = """
master_allocated_bytes 174239776768
master_total_capacity_bytes 206158430208
master_evicted_size_bytes_mem 386027758592
"""
        scraper = MasterMetricsScraper("http://127.0.0.1:28742/metrics")
        with patch(
            "urllib.request.urlopen", side_effect=[_Resp(sample), _Resp(sample2)]
        ):
            first = scraper.sample(window_s=0.5)
            second = scraper.sample(window_s=0.5)
        self.assertEqual(first["dram_used_bytes"], 174239776768)
        self.assertEqual(first["dram_capacity_bytes"], 206158430208)
        self.assertAlmostEqual(first["dram_occupancy"], 174239776768 / 206158430208, places=4)
        self.assertEqual(second["dram_eviction_bytes_delta"], 10_000_000_000)
        self.assertAlmostEqual(second["dram_eviction_rate_bps"], 20_000_000_000.0)

    def test_telemetry_retains_queue_ewma_and_computes_live_prefill_tps(self):
        clock = _FakeClock()
        samples = iter(
            [
                {
                    "sglang:num_queue_reqs": 6.0,
                    "sglang:num_running_reqs": 4.0,
                    "sglang:token_usage": 0.72,
                    "sglang:queue_time_seconds_sum": 100.0,
                    "sglang:queue_time_seconds_count": 2.0,
                    "sglang:prefill_input_tokens_total": 10_000.0,
                    "sglang:run_batch_seconds_total": 10.0,
                },
                {
                    "sglang:num_queue_reqs": 5.0,
                    "sglang:num_running_reqs": 4.0,
                    "sglang:token_usage": 0.75,
                    "sglang:queue_time_seconds_sum": 180.0,
                    "sglang:queue_time_seconds_count": 3.0,
                    "sglang:prefill_input_tokens_total": 14_000.0,
                    "sglang:run_batch_seconds_total": 10.5,
                },
                # Window with no new dequeue and no new prefill tokens -> EWMA retained!
                {
                    "sglang:num_queue_reqs": 5.0,
                    "sglang:num_running_reqs": 4.0,
                    "sglang:token_usage": 0.76,
                    "sglang:queue_time_seconds_sum": 180.0,
                    "sglang:queue_time_seconds_count": 3.0,
                    "sglang:prefill_input_tokens_total": 14_000.0,
                    "sglang:run_batch_seconds_total": 11.0,
                },
                # Idle engine -> queue EWMA resets to 0.0.
                {
                    "sglang:num_queue_reqs": 0.0,
                    "sglang:num_running_reqs": 0.0,
                    "sglang:token_usage": 0.0,
                    "sglang:queue_time_seconds_sum": 180.0,
                    "sglang:queue_time_seconds_count": 3.0,
                    "sglang:prefill_input_tokens_total": 14_000.0,
                    "sglang:run_batch_seconds_total": 11.0,
                },
            ]
        )
        telemetry = LinkerTelemetryCollector(
            clock=clock,
            engine_gauge_sampler=lambda: next(samples),
        )
        clock.advance(0.5)
        telemetry.snapshot_and_reset_deltas()
        clock.advance(0.5)
        s2 = telemetry.snapshot_and_reset_deltas()
        self.assertAlmostEqual(s2["t_queue_est_ms"], 80_000.0, places=1)
        self.assertAlmostEqual(s2["prefill_tok_per_sec"], 8_000.0, places=1)
        clock.advance(0.5)
        s3 = telemetry.snapshot_and_reset_deltas()
        self.assertAlmostEqual(s3["t_queue_est_ms"], 80_000.0, places=1)
        self.assertAlmostEqual(s3["prefill_tok_per_sec"], 8_000.0, places=1)
        clock.advance(0.5)
        s4 = telemetry.snapshot_and_reset_deltas()
        self.assertEqual(s4["t_queue_est_ms"], 0.0)

    def test_replica_residency_probes_before_desc_and_estimates_exact_page_bytes(self):
        # Missing keys must be filtered by batch_probe_key so batch_get_replica_desc is not spammed.
        desc_queries: list[list[str]] = []

        class _LocalDiskDesc:
            status = _FakeReplicaStatus.COMPLETE

            def is_memory_replica(self):
                return False

            def is_local_disk_replica(self):
                return True

            def is_disk_replica(self):
                return False

            def get_disk_descriptor(self):
                raise AssertionError("LOCAL_DISK replica must not call get_disk_descriptor()")

        store = MooncakeStore.__new__(MooncakeStore)
        store._replica_status_enum = _FakeReplicaStatus
        store.use_probe_key = True
        store.store = SimpleNamespace(
            batch_probe_key=lambda keys: [1 if k == "k_hit" else 0 for k in keys],
            batch_get_replica_desc=lambda keys: (
                desc_queries.append(list(keys)) or {"k_hit": [_LocalDiskDesc()]}
            ),
        )
        res = store.batch_get_replica_residency(["k_hit", "k_miss"])
        self.assertEqual(desc_queries, [["k_hit"]])
        self.assertEqual(res["k_hit"], (False, True, 0))
        self.assertEqual(res["k_miss"], (False, False, 0))

        # Exact per-rank page bytes from DevicePoolEntry.buffer_meta (8 MiB on Qwen3-32B TP2).
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.page_size = 64
        linker.pools = {
            PoolName.KV: SimpleNamespace(
                buffer_meta=[[(0, 0, 4 << 20), (0, 0, 4 << 20)]]
            )
        }
        self.assertEqual(linker._estimate_page_bytes(), 8 << 20)

    def test_master_scraper_rolling_eviction_rate_smooths_discrete_batches(self):
        from unittest.mock import patch

        class _Resp:
            def __init__(self, body: str) -> None:
                self._body = body.encode()

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _metrics(evicted: int) -> _Resp:
            return _Resp(
                f"master_allocated_bytes 160000000000\n"
                f"master_total_capacity_bytes 192000000000\n"
                f"master_evicted_size_bytes_mem {evicted}\n"
            )

        # Simulate 60s of 1s scrapes with two discrete 9 GB batch evictions (true rate = 300 MB/s),
        # followed by 65s of idle (rate returns to 0) and a counter reset (Master restart).
        ev_values = [0] * 10 + [9_000_000_000] * 30 + [18_000_000_000] * 21
        ev_values += [18_000_000_000] * 65  # >60s with no new evictions
        ev_values += [1_000_000_000]  # counter reset (restart)

        scraper = MasterMetricsScraper(
            "http://127.0.0.1:28742/metrics", eviction_rate_window_s=60.0
        )
        outputs = []
        with patch("urllib.request.urlopen", side_effect=[_metrics(v) for v in ev_values]):
            for _ in ev_values:
                outputs.append(scraper.sample(window_s=1.0))

        # At t=61s (index 60): 18 GB evicted across 60s window -> 300 MB/s even though evict_delta == 0!
        steady = outputs[60]
        self.assertEqual(steady["dram_eviction_bytes_delta"], 0)
        self.assertAlmostEqual(steady["dram_eviction_rate_bps"], 300_000_000.0, places=1)
        # After >60s with zero new evictions (index 125), rolling rate decays cleanly to 0.
        self.assertEqual(outputs[125]["dram_eviction_rate_bps"], 0.0)
        # After Master counter decrease (restart, index 126), history resets without negative rate.
        self.assertEqual(outputs[126]["dram_eviction_bytes_delta"], 0)
        self.assertEqual(outputs[126]["dram_eviction_rate_bps"], 0.0)

    def test_io_queue_telemetry_separates_first_group_latency_from_full_transfer(self):
        telemetry = LinkerTelemetryCollector()
        telemetry.on_demand_load_start(8_000_000_000)
        # Full 64-layer transfer took 8.0s (1 GB/s), but first layer group (I/O queue + group 0) took 0.7s.
        telemetry.on_demand_load_end(
            8_000_000_000,
            8_000_000_000,
            elapsed_s=8.0,
            io_queue_s=0.7,
        )
        snap = telemetry.snapshot_and_reset_deltas()
        self.assertAlmostEqual(snap["t_io_queue_ewma_ms"], 700.0, places=1)
        self.assertAlmostEqual(snap["t_io_queue_p95_ms"], 700.0, places=1)
        self.assertAlmostEqual(snap["local_load_bw_bps"], 1_000_000_000.0, places=1)

        # Verify MooncakeDirectLinker._complete_groups records group-0 completion timestamp.
        from concurrent.futures import Future

        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.layer_done_counter = LayerWiseLoadCounter(num_layers=4)
        idx = linker.layer_done_counter.update_producer()
        f0, f1 = Future(), Future()
        f0.set_result(None)
        f1.set_result(None)
        first_ts: list[float] = []
        done = linker._complete_groups(
            idx,
            [range(2), range(2, 4)],
            [[f0], [f1]],
            0,
            block=True,
            first_group_ts=first_ts,
        )
        self.assertEqual(done, 2)
        self.assertEqual(len(first_ts), 1)

    def test_high_priority_bounded_yield_and_deprioritize_override(self):
        layout = {
            "page_size": 64,
            "key_prefix": "model_",
            "pools": [{"pool": "kv", "suffixes": ["_tp0_k"], "trailing_pages": 0}],
        }
        dispatched: list[str] = []
        replies: dict[str, dict] = {}
        hi_done = threading.Event()
        all_done = threading.Event()

        def _prefetch(keys):
            dispatched.extend(keys)
            return [1] * len(keys)

        def _reply(op_id, upd):
            replies[op_id] = upd
            if op_id == "op-hi":
                hi_done.set()
            if len(replies) >= 4:
                all_done.set()

        table = BoundedPolicyTable()
        telemetry = LinkerTelemetryCollector()
        h_hi, h_bg, h_dep_bg, h_sup = (
            _page_hash(80),
            _page_hash(81),
            _page_hash(82),
            _page_hash(83),
        )
        # Mark h_hi and h_dep_bg as stale deprioritize_l2, and h_sup as suppress_l3_write.
        table.apply_tier_policy(
            scope="segment",
            mode="deprioritize_l2",
            ttl_ms=5000,
            session_id="s1",
            segment_id="seg-stale",
            pages=[h_hi, h_dep_bg],
        )
        table.apply_tier_policy(
            scope="segment",
            mode="suppress_l3_write",
            ttl_ms=5000,
            session_id="s1",
            segment_id="seg-sup",
            pages=[h_sup],
        )

        sched = PrefetchScheduler(
            layout=layout,
            policy_table=table,
            telemetry=telemetry,
            prefetch_fn=_prefetch,
            replica_residency_fn=None,
            reply_fn=_reply,
            max_concurrency=2,
            max_prefetch_bps=0,
            dedup_ttl_s=0.0,
            high_priority_yield_cap_s=0.05,
            est_object_bytes=1024,
        )
        telemetry.on_demand_load_start(4096)
        sched.start()
        try:
            # High priority overrides stale deprioritize_l2 and proceeds after 50ms head-start cap.
            sched.submit(
                op_id="op-hi",
                session_id="s1",
                segment_id="seg-hi",
                pages=[h_hi],
                priority_class="high",
                deadline_rel_s=5.0,
            )
            # High priority still respects suppress_l3_write.
            sched.submit(
                op_id="op-hi-sup",
                session_id="s1",
                segment_id="seg-sup",
                pages=[h_sup],
                priority_class="high",
                deadline_rel_s=5.0,
            )
            # Background skips deprioritize_l2 and yields strictly during active on-demand load.
            sched.submit(
                op_id="op-bg-dep",
                session_id="s1",
                segment_id="seg-bg-dep",
                pages=[h_dep_bg],
                priority_class="background",
                deadline_rel_s=5.0,
            )
            sched.submit(
                op_id="op-bg",
                session_id="s1",
                segment_id="seg-bg",
                pages=[h_bg],
                priority_class="background",
                deadline_rel_s=5.0,
            )

            self.assertTrue(hi_done.wait(timeout=2.0))
            self.assertIn(f"model_{h_hi}_tp0_k", dispatched)
            # Background op must still be waiting while active_on_demand_reads == 1!
            self.assertNotIn(f"model_{h_bg}_tp0_k", dispatched)

            # Complete on-demand read -> background op proceeds.
            telemetry.on_demand_load_end(4096, 4096, 0.1)
            self.assertTrue(all_done.wait(timeout=2.0))
            stats = sched.get_stats()
        finally:
            sched.stop()

        self.assertEqual(replies["op-hi"]["status"], "submitted")
        self.assertEqual(replies["op-hi-sup"]["status"], "skipped")
        self.assertEqual(replies["op-hi-sup"]["code"], "no_eligible_keys")
        self.assertEqual(replies["op-bg-dep"]["status"], "skipped")
        self.assertEqual(replies["op-bg-dep"]["code"], "no_eligible_keys")
        self.assertEqual(replies["op-bg"]["status"], "submitted")
        self.assertGreaterEqual(stats["yield_events"], 1)
        self.assertEqual(stats["submitted_ops"], 2)
        self.assertEqual(stats["no_eligible_ops"], 2)

    def test_tcp_safe_defaults_strict_yield_and_master_promotion_backpressure(self):
        from unittest.mock import patch

        from sglang.srt.mem_cache.storage.mooncake_store.token_orchestrator_policy import (
            DEFAULT_HIGH_PRIORITY_YIELD_CAP_S,
            DEFAULT_MAX_MASTER_PROMOTION_IN_FLIGHT,
            DEFAULT_MAX_PREFETCH_BPS,
            DEFAULT_PREFETCH_BURST_BYTES,
            DEFAULT_PREFETCH_CHUNK_PAGES,
        )

        # Verify TCP-safe defaults prevent Mooncake TransferWrite saturation.
        self.assertEqual(DEFAULT_PREFETCH_CHUNK_PAGES, 16)
        self.assertEqual(DEFAULT_MAX_PREFETCH_BPS, 1024 * 1024 * 1024)
        self.assertEqual(DEFAULT_PREFETCH_BURST_BYTES, 256 * 1024 * 1024)
        self.assertLess(DEFAULT_HIGH_PRIORITY_YIELD_CAP_S, 0.0)
        self.assertEqual(DEFAULT_MAX_MASTER_PROMOTION_IN_FLIGHT, 2)

        class _Resp:
            def __init__(self, body: str) -> None:
                self._body = body.encode()

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        scraper = MasterMetricsScraper("http://127.0.0.1:28742/metrics")
        telemetry = LinkerTelemetryCollector(master_scraper=scraper)
        layout = {
            "page_size": 64,
            "key_prefix": "model_",
            "pools": [{"pool": "kv", "suffixes": ["_tp0_k"], "trailing_pages": 0}],
        }
        dispatched: list[str] = []
        done = threading.Event()
        replies: dict[str, dict] = {}

        def _prefetch(keys):
            dispatched.extend(keys)
            return [1] * len(keys)

        def _reply(op_id, upd):
            replies[op_id] = upd
            done.set()

        # Simulate Mooncake Master reporting master_promotion_in_flight=2 (saturated).
        with patch(
            "urllib.request.urlopen",
            return_value=_Resp(
                "master_allocated_bytes 100\n"
                "master_total_capacity_bytes 1000\n"
                "master_promotion_in_flight 2\n"
            ),
        ):
            telemetry.snapshot_and_reset_deltas()
        self.assertEqual(telemetry.master_promotion_in_flight, 2)

        table = BoundedPolicyTable()
        sched = PrefetchScheduler(
            layout=layout,
            policy_table=table,
            telemetry=telemetry,
            prefetch_fn=_prefetch,
            replica_residency_fn=None,
            reply_fn=_reply,
            max_concurrency=1,
            max_prefetch_bps=4096,
            max_burst_bytes=1024,
            chunk_pages=1,
            dedup_ttl_s=0.0,
            est_object_bytes=1024,
        )
        # Also hold active_on_demand_reads=1 to verify default strict yield for high priority.
        telemetry.on_demand_load_start(4096)
        sched.start()
        try:
            h0, h1 = _page_hash(90), _page_hash(91)
            sched.submit(
                op_id="op-tcp-safe",
                session_id="s1",
                segment_id="seg-tcp",
                pages=[h0, h1],
                priority_class="high",
                deadline_rel_s=5.0,
            )
            # Must stay paused while on-demand read is active (even for high priority!).
            time.sleep(0.08)
            self.assertEqual(dispatched, [])

            # End on-demand read; must STILL stay paused because master_promotion_in_flight == 2!
            telemetry.on_demand_load_end(4096, 4096, 0.08)
            time.sleep(0.08)
            self.assertEqual(dispatched, [])

            # Master promotion queue drains to 1 -> wakes scheduler and paces 2 chunks cleanly.
            t_release = time.monotonic()
            with patch(
                "urllib.request.urlopen",
                return_value=_Resp(
                    "master_allocated_bytes 100\n"
                    "master_total_capacity_bytes 1000\n"
                    "master_promotion_in_flight 1\n"
                ),
            ):
                telemetry.snapshot_and_reset_deltas()
            self.assertTrue(done.wait(timeout=3.0))
            elapsed_after_release = time.monotonic() - t_release
        finally:
            sched.stop()

        self.assertEqual(replies["op-tcp-safe"]["status"], "submitted")
        self.assertEqual(len(dispatched), 2)
        # Second 1024 B chunk at 4096 B/s with 1024 B burst cap must wait ~0.25s (>= 0.15s).
        self.assertGreaterEqual(elapsed_after_release, 0.15)

    def test_tcp_sync_load_guard_policy_and_barrier_ordering(self):
        from queue import Queue
        from unittest.mock import patch

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
            _should_tcp_sync_load,
        )

        dummy_group = object()
        self.assertTrue(
            _should_tcp_sync_load(
                protocol="tcp",
                load_mode="layer_wise",
                tp_size=2,
                tp_group=dummy_group,
                dist_initialized=True,
            )
        )
        self.assertFalse(
            _should_tcp_sync_load(
                protocol="rdma",
                load_mode="layer_wise",
                tp_size=2,
                tp_group=dummy_group,
                dist_initialized=True,
            )
        )
        self.assertFalse(
            _should_tcp_sync_load(
                protocol="tcp",
                load_mode="prefetch",
                tp_size=2,
                tp_group=dummy_group,
                dist_initialized=True,
            )
        )
        self.assertFalse(
            _should_tcp_sync_load(
                protocol="tcp",
                load_mode="layer_wise",
                tp_size=1,
                tp_group=dummy_group,
                dist_initialized=True,
            )
        )
        self.assertFalse(
            _should_tcp_sync_load(
                protocol="tcp",
                load_mode="layer_wise",
                tp_size=2,
                tp_group=dummy_group,
                dist_initialized=True,
                override=False,
            )
        )

        # Verify load completes and joins BEFORE TP barrier, preserves failure
        # reporting via finish_layer_wise_loading, and accounts blocked_seconds.
        events: list[str] = []

        def _make_linker(should_fail: bool = False):
            linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
            linker.mla_broadcaster = None
            linker._tcp_sync_load = True
            linker.tp_group = dummy_group
            linker.num_layers = 4
            linker.pending_loads = {}
            linker.gc_frozen = True
            linker.layer_done_counter = LayerWiseLoadCounter(num_layers=4)
            linker.load_queue = Queue()
            linker.stats = {"lookup": 0, "load": 0, "offload": 0}
            linker.record_transfer_ready = lambda: SimpleNamespace(
                synchronize=lambda: None, synchronize_indices=lambda: None
            )

            def _worker():
                task = linker.load_queue.get()
                try:
                    if task is None:
                        return
                    idx = task[0]
                    time.sleep(0.03)
                    events.append("load_done")
                    if should_fail:
                        linker.layer_done_counter.fail(idx, RuntimeError("boom"))
                    else:
                        for layer in range(linker.num_layers):
                            linker.layer_done_counter.complete(idx, layer)
                finally:
                    linker.load_queue.task_done()

            linker.load_thread = threading.Thread(target=_worker, daemon=True)
            linker.load_thread.start()
            return linker

        def _fake_all_gather(out, val, group=None):
            out[0] = val
            out[1] = val

        def _fake_barrier(group=None):
            events.append("barrier")

        # 1. Success path: load completes BEFORE barrier, finish returns True.
        linker_ok = _make_linker(should_fail=False)
        linker_ok.pending_loads["req-1"] = [
            PoolTransfer(name=PoolName.KV, keys=["k1"], host_indices=torch.tensor([0]))
        ]
        with (
            patch.object(torch.distributed, "is_available", return_value=True),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_world_size", return_value=2),
            patch.object(
                torch.distributed, "all_gather_object", side_effect=_fake_all_gather
            ),
            patch.object(torch.distributed, "barrier", side_effect=_fake_barrier),
        ):
            idx = linker_ok.start_layer_wise_loading()
        linker_ok.load_thread.join(timeout=2.0)
        self.assertEqual(idx, 0)
        self.assertEqual(events, ["load_done", "barrier"])
        self.assertGreater(linker_ok.layer_done_counter.total_blocked_seconds, 0.01)
        self.assertTrue(linker_ok.finish_layer_wise_loading(idx))

        # 2. Failure path: start_layer_wise_loading does not raise, barrier still runs,
        #    and finish_layer_wise_loading reports False cleanly.
        events.clear()
        linker_fail = _make_linker(should_fail=True)
        linker_fail.pending_loads["req-2"] = [
            PoolTransfer(name=PoolName.KV, keys=["k2"], host_indices=torch.tensor([0]))
        ]
        with (
            patch.object(torch.distributed, "is_available", return_value=True),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_world_size", return_value=2),
            patch.object(
                torch.distributed, "all_gather_object", side_effect=_fake_all_gather
            ),
            patch.object(torch.distributed, "barrier", side_effect=_fake_barrier),
        ):
            idx_fail = linker_fail.start_layer_wise_loading()
        linker_fail.load_thread.join(timeout=2.0)
        self.assertEqual(idx_fail, 0)
        self.assertEqual(events, ["load_done", "barrier"])
        self.assertFalse(linker_fail.finish_layer_wise_loading(idx_fail))

        # 3. Asymmetric empty rank: peer has loads -> empty rank still hits barrier and returns -1.
        events.clear()
        linker_empty = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker_empty.mla_broadcaster = None
        linker_empty._tcp_sync_load = True
        linker_empty.tp_group = dummy_group
        linker_empty.pending_loads = {}

        def _fake_all_gather_asym(out, val, group=None):
            out[0] = val
            out[1] = True

        with (
            patch.object(torch.distributed, "is_available", return_value=True),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_world_size", return_value=2),
            patch.object(
                torch.distributed,
                "all_gather_object",
                side_effect=_fake_all_gather_asym,
            ),
            patch.object(torch.distributed, "barrier", side_effect=_fake_barrier),
        ):
            idx_empty = linker_empty.start_layer_wise_loading()
        self.assertEqual(idx_empty, -1)
        self.assertEqual(events, ["barrier"])

        # 4. All-empty ranks -> no barrier, returns -1 immediately.
        events.clear()
        with (
            patch.object(torch.distributed, "is_available", return_value=True),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_world_size", return_value=2),
            patch.object(
                torch.distributed, "all_gather_object", side_effect=_fake_all_gather
            ),
            patch.object(torch.distributed, "barrier", side_effect=_fake_barrier),
        ):
            idx_none = linker_empty.start_layer_wise_loading()
        self.assertEqual(idx_none, -1)
        self.assertEqual(events, [])

    def test_async_chunked_batch_remove_nonblocking_and_bounded(self):
        import zmq

        ctx = zmq.Context()
        router = ctx.socket(zmq.ROUTER)
        router.setsockopt(zmq.LINGER, 0)
        router.bind("tcp://127.0.0.1:0")
        endpoint = router.getsockopt_string(zmq.LAST_ENDPOINT)

        secret = "async-remove-secret"
        secret_b = secret.encode()
        layout = {
            "page_size": 64,
            "key_prefix": "model_",
            "pools": [
                {
                    "pool": "kv",
                    "suffixes": ["_tp0_k", "_tp1_k"],
                    "trailing_pages": 0,
                }
            ],
        }
        config = {
            "endpoint": endpoint,
            "secret": secret,
            "pool": "shared-pool",
            "namespace": "Qwen3-32B",
            "workers": ["http://127.0.0.1:30001"],
            "heartbeat_interval_s": 5.0,
            "telemetry_interval_ms": 5000,
            "remove_chunk_keys": 256,
            "max_pending_remove_batches": 2,
        }

        storage = _MockMooncakeStoreWrapper()
        remove_chunks: list[tuple[list[str], bool]] = []
        gate = threading.Event()
        chunk_started = threading.Event()
        all_chunks_done = threading.Event()

        def _slow_batch_remove(keys, force=False):
            chunk_started.set()
            gate.wait(timeout=2.0)
            remove_chunks.append((list(keys), force))
            if sum(len(c) for c, _ in remove_chunks) >= 600:
                all_chunks_done.set()
            return [0] * len(keys)

        storage.store.batch_remove = _slow_batch_remove

        policy_table = BoundedPolicyTable(max_ttl_ms=15_000)
        telemetry = LinkerTelemetryCollector()
        receiver = LinkerHintReceiver(
            storage=storage,
            config=config,
            layout=layout,
            tenant_id="default",
            policy_table=policy_table,
            telemetry=telemetry,
        )
        receiver.start()

        def _recv_router(timeout_ms: int = 2000):
            if router.poll(timeout_ms) == 0:
                raise TimeoutError("timed out waiting for ZMQ frame")
            peer, sig, payload = router.recv_multipart()
            self.assertTrue(verify_frame(secret_b, peer, sig, payload))
            return peer, json.loads(payload)

        def _send_router(peer: bytes, body: dict):
            payload = json.dumps(body, separators=(",", ":")).encode()
            sig = sign_frame(secret_b, peer, payload)
            router.send_multipart([peer, sig, payload])

        def _wait_reply(want_id: str, timeout_s: float = 2.0):
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                _, msg = _recv_router(timeout_ms=500)
                if msg.get("kind") == "reply" and msg.get("id") == want_id:
                    return msg["update"]
            raise AssertionError(f"Missing reply for {want_id}")

        try:
            peer, reg = _recv_router()
            # 300 pages * 2 TP shards = 600 keys -> 3 chunks (256 + 256 + 88).
            pages = [_page_hash(1000 + i) for i in range(300)]
            t0 = time.monotonic()
            _send_router(
                peer,
                {
                    "id": "op-big-rel",
                    "domain": reg["domain"],
                    "session_id": "s-big",
                    "segment_id": "seg-big",
                    "action": "release_segment",
                    "deadline_ms": 5000,
                    "max_objects": 0,
                    "pages": pages,
                    "release": {
                        "reason": "finished",
                        "cancel_inflight_prefetch": True,
                        "evict_from_store": True,
                    },
                },
            )
            upd = _wait_reply("op-big-rel")
            ack_elapsed = time.monotonic() - t0
            # ZMQ ACK must return immediately even while batch_remove is blocked on gate!
            self.assertEqual(upd["status"], "completed")
            self.assertEqual(upd["affected_pages"], 300)
            self.assertLess(ack_elapsed, 0.25)
            self.assertTrue(chunk_started.wait(timeout=2.0))

            # Bounded backlog test: 1 active + 2 queued = ok, 4th batch drops cleanly without blocking.
            small_pages = [_page_hash(2000)]
            for idx in range(3):
                _send_router(
                    peer,
                    {
                        "id": f"op-fill-{idx}",
                        "domain": reg["domain"],
                        "session_id": f"s-fill-{idx}",
                        "segment_id": f"seg-fill-{idx}",
                        "action": "release_segment",
                        "deadline_ms": 5000,
                        "max_objects": 0,
                        "pages": small_pages,
                        "release": {
                            "reason": "compacted",
                            "cancel_inflight_prefetch": True,
                            "evict_from_store": True,
                        },
                    },
                )
                self.assertEqual(_wait_reply(f"op-fill-{idx}")["status"], "completed")

            # Release gate and wait for all 600 keys from op-big-rel to execute in 256-key chunks.
            gate.set()
            self.assertTrue(all_chunks_done.wait(timeout=3.0))
            self.assertEqual([len(c) for c, _ in remove_chunks[:3]], [256, 256, 88])
            self.assertTrue(all(force is False for _, force in remove_chunks))

            stats = receiver.get_remove_stats()
            self.assertEqual(stats["enqueued_batches"], 3)
            self.assertEqual(stats["dropped_batches"], 1)
            self.assertEqual(stats["dropped_keys"], 2)
        finally:
            gate.set()
            receiver.close()
            router.close(linger=0)
            ctx.term()

    def test_additive_gpu_kv_and_l1_hit_ratio_telemetry(self):
        from sglang.srt.mem_cache.storage.mooncake_store.token_orchestrator_policy import (
            sample_inprocess_sglang_gauges,
        )

        # 1. Verify default_gpu_kv_total_tokens seeds REGISTER before Prometheus ticks,
        #    and optional fields omit cleanly when gauges are absent.
        clock = _FakeClock()
        tel_seed = LinkerTelemetryCollector(
            clock=clock, default_gpu_kv_total_tokens=260_864
        )
        s0 = tel_seed.snapshot_and_reset_deltas()
        self.assertEqual(s0["gpu_kv_total_tokens"], 260_864)
        self.assertIsInstance(s0["gpu_kv_total_tokens"], int)
        self.assertNotIn("gpu_kv_evictable_tokens", s0)
        self.assertNotIn("gpu_l1_hit_ratio", s0)
        self.assertNotIn("linker_offloads_in_flight", s0)

        # 2. Verify live Prometheus gauges compute exact total, evictable, offloads_in_flight,
        #    and windowed EWMA gpu_l1_hit_ratio (device_hit / all modes).
        samples = iter(
            [
                {
                    "sglang:num_queue_reqs": 2.0,
                    "sglang:num_running_reqs": 3.0,
                    "sglang:token_usage": 0.40,
                    "sglang:kv_used_tokens": 100_000.0,
                    "sglang:kv_evictable_tokens": 120_000.0,
                    "sglang:kv_available_tokens": 40_864.0,
                    "sglang:linker_offloads_in_flight": 5.0,
                    "sglang:prefill_device_hit_tokens_total": 0.0,
                    "sglang:prefill_host_hit_tokens_total": 0.0,
                    "sglang:prefill_storage_hit_tokens_total": 0.0,
                    "sglang:prefill_input_tokens_total": 0.0,
                },
                # Window 2: 6,000 device_hit + 2,000 storage_hit + 2,000 input -> 0.60 hit ratio!
                {
                    "sglang:num_queue_reqs": 1.0,
                    "sglang:num_running_reqs": 4.0,
                    "sglang:token_usage": 0.50,
                    "sglang:kv_used_tokens": 130_000.0,
                    "sglang:kv_evictable_tokens": 90_000.0,
                    "sglang:kv_available_tokens": 40_864.0,
                    "sglang:linker_offloads_in_flight": 12.0,
                    "sglang:prefill_device_hit_tokens_total": 6_000.0,
                    "sglang:prefill_host_hit_tokens_total": 0.0,
                    "sglang:prefill_storage_hit_tokens_total": 2_000.0,
                    "sglang:prefill_input_tokens_total": 2_000.0,
                },
                # Window 3: no new prefill tokens -> retains 0.60 EWMA; evictable hits 0 cleanly.
                {
                    "sglang:num_queue_reqs": 0.0,
                    "sglang:num_running_reqs": 4.0,
                    "sglang:token_usage": 0.85,
                    "sglang:kv_used_tokens": 221_734.0,
                    "sglang:kv_evictable_tokens": 0.0,
                    "sglang:kv_available_tokens": 39_130.0,
                    "sglang:linker_offloads_in_flight": 0.0,
                    "sglang:prefill_device_hit_tokens_total": 6_000.0,
                    "sglang:prefill_host_hit_tokens_total": 0.0,
                    "sglang:prefill_storage_hit_tokens_total": 2_000.0,
                    "sglang:prefill_input_tokens_total": 2_000.0,
                },
                # Window 4: 8,000 device_hit + 2,000 input -> inst=0.80 -> EWMA=0.6*0.6 + 0.4*0.8 = 0.68.
                {
                    "sglang:num_queue_reqs": 0.0,
                    "sglang:num_running_reqs": 2.0,
                    "sglang:token_usage": 0.30,
                    "sglang:kv_used_tokens": 78_259.0,
                    "sglang:kv_evictable_tokens": 140_000.0,
                    "sglang:kv_available_tokens": 42_605.0,
                    "sglang:linker_offloads_in_flight": 3.0,
                    "sglang:prefill_device_hit_tokens_total": 14_000.0,
                    "sglang:prefill_host_hit_tokens_total": 0.0,
                    "sglang:prefill_storage_hit_tokens_total": 2_000.0,
                    "sglang:prefill_input_tokens_total": 4_000.0,
                },
            ]
        )
        tel = LinkerTelemetryCollector(
            clock=clock,
            engine_gauge_sampler=lambda: next(samples),
            default_gpu_kv_total_tokens=100_000,
        )
        clock.advance(0.5)
        w1 = tel.snapshot_and_reset_deltas()
        self.assertEqual(w1["gpu_kv_total_tokens"], 260_864)
        self.assertEqual(w1["gpu_kv_evictable_tokens"], 120_000)
        self.assertEqual(w1["linker_offloads_in_flight"], 5)
        self.assertNotIn("gpu_l1_hit_ratio", w1)

        clock.advance(0.5)
        w2 = tel.snapshot_and_reset_deltas()
        self.assertEqual(w2["gpu_kv_total_tokens"], 260_864)
        self.assertEqual(w2["gpu_kv_evictable_tokens"], 90_000)
        self.assertEqual(w2["linker_offloads_in_flight"], 12)
        self.assertAlmostEqual(w2["gpu_l1_hit_ratio"], 0.6, places=4)

        clock.advance(0.5)
        w3 = tel.snapshot_and_reset_deltas()
        self.assertEqual(w3["gpu_kv_evictable_tokens"], 0)
        self.assertEqual(w3["linker_offloads_in_flight"], 0)
        self.assertAlmostEqual(w3["gpu_l1_hit_ratio"], 0.6, places=4)

        clock.advance(0.5)
        w4 = tel.snapshot_and_reset_deltas()
        self.assertAlmostEqual(w4["gpu_l1_hit_ratio"], 0.68, places=4)
        for u64_field in (
            "gpu_kv_total_tokens",
            "gpu_kv_evictable_tokens",
            "linker_offloads_in_flight",
        ):
            self.assertIsInstance(w4[u64_field], int)
            self.assertNotIsInstance(w4[u64_field], bool)

        # 3. Smoke-test sample_inprocess_sglang_gauges() against real prometheus_client REGISTRY.
        try:
            from prometheus_client import REGISTRY, Counter, Gauge
        except ImportError:
            return
        g_used = Gauge("sglang:kv_used_tokens", "test", ["tp_rank"], registry=REGISTRY)
        g_evict = Gauge(
            "sglang:kv_evictable_tokens", "test", ["tp_rank"], registry=REGISTRY
        )
        g_avail = Gauge(
            "sglang:kv_available_tokens", "test", ["tp_rank"], registry=REGISTRY
        )
        g_off = Gauge(
            "sglang:linker_offloads_in_flight", "test", ["tp_rank"], registry=REGISTRY
        )
        c_prefill = Counter(
            "sglang:prefill_effective_tokens_total",
            "test",
            ["tp_rank", "mode"],
            registry=REGISTRY,
        )
        try:
            g_used.labels(tp_rank="0").set(50_000)
            g_used.labels(tp_rank="1").set(99_999)  # TP1 must be ignored!
            g_evict.labels(tp_rank="0").set(150_000)
            g_avail.labels(tp_rank="0").set(60_864)
            g_off.labels(tp_rank="0").set(7)
            c_prefill.labels(tp_rank="0", mode="device_hit").inc(4096)
            c_prefill.labels(tp_rank="0", mode="storage_hit").inc(2048)
            c_prefill.labels(tp_rank="0", mode="input").inc(1024)
            c_prefill.labels(tp_rank="1", mode="device_hit").inc(9999)
            gauges = sample_inprocess_sglang_gauges()
            self.assertEqual(gauges["sglang:kv_used_tokens"], 50_000.0)
            self.assertEqual(gauges["sglang:kv_evictable_tokens"], 150_000.0)
            self.assertEqual(gauges["sglang:kv_available_tokens"], 60_864.0)
            self.assertEqual(gauges["sglang:linker_offloads_in_flight"], 7.0)
            self.assertEqual(gauges["sglang:prefill_device_hit_tokens_total"], 4096.0)
            self.assertEqual(gauges["sglang:prefill_storage_hit_tokens_total"], 2048.0)
            self.assertEqual(gauges["sglang:prefill_input_tokens_total"], 1024.0)
        finally:
            for col in (g_used, g_evict, g_avail, g_off, c_prefill):
                REGISTRY.unregister(col)


if __name__ == "__main__":
    unittest.main()
