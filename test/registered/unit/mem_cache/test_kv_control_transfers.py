# SPDX-License-Identifier: Apache-2.0

import ctypes
import threading
import unittest
from array import array
from concurrent.futures import Future
from itertools import accumulate, product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch
from sglang.srt.managers.kv_control.contracts import Status
from sglang.srt.managers.kv_control.service import ServiceConfig
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store import mooncake_direct_linker
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    ExternalCacheHitMarker,
    TransferReady,
)
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology
from test_kv_control_cache import KVCacheTestCase, insert, match_len, target
from test_kv_control_protection import pin_payload
from test_unified_cache_linker import _FakeLinker

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def transfer_payload(tokens, source, destination, **kwargs):
    return dict(
        target=msgspec.to_builtins(target(tokens)),
        source={"tier": source},
        destination={"tier": destination},
        **kwargs,
    )


class _CpuMooncakeClient:
    """Exercise the real Mooncake adapter against an in-memory object store."""

    def __init__(self):
        self.buffers = []
        self.objects = {}
        self.hinted_keys = []

    def register_buffer(self, ptr, size):
        self.buffers.append((ptr, ptr + size))
        return 0

    def _check_range(self, ptr, size):
        assert any(start <= ptr < ptr + size <= end for start, end in self.buffers)

    def batch_is_exist(self, keys, *, options=None):
        if options is not None and options.prefetch_to_memory:
            self.hinted_keys.extend(keys)
        return [int(key in self.objects) for key in keys]

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes, config):
        for key, addresses, lengths in zip(keys, ptrs, sizes, strict=True):
            chunks = []
            for ptr, size in zip(addresses, lengths, strict=True):
                self._check_range(ptr, size)
                chunks.append(ctypes.string_at(ptr, size))
            self.objects[key] = b"".join(chunks)
        return [0] * len(keys)

    def batch_get_session_start(self, keys):
        return [0] * len(keys)

    def batch_get_session_end(self, keys):
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, ptrs, sizes):
        offsets = [list(accumulate(s[:-1], initial=0)) for s in sizes]
        return self.batch_get_into_multi_buffer_ranges(keys, ptrs, sizes, offsets)

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        for key, addresses, lengths, starts in zip(
            keys, ptrs, sizes, offsets, strict=True
        ):
            for ptr, size, offset in zip(addresses, lengths, starts, strict=True):
                self._check_range(ptr, size)
                data = self.objects[key][offset : offset + size]
                assert len(data) == size
                ctypes.memmove(ptr, data, size)
        return [sum(s) for s in sizes]


class TestMHADirectLinkerKVControl(KVCacheTestCase):
    def test_mha_offload_hint_and_restore(self):
        for mode, (tp_size, tp_rank) in product(
            ("layer_wise", "prefetch"), ((1, 0), (2, 1))
        ):
            config = {"load_mode": mode, "linker_load_layer_group": 2}
            with (
                self.subTest(mode=mode, tp_size=tp_size, tp_rank=tp_rank),
                published_topology(
                    tp_size=tp_size,
                    enable_unified_cache_external_linker=True,
                    unified_cache_external_linker_backend="mooncake",
                    unified_cache_external_linker_config=config,
                ) as args,
            ):
                self._round_trip(args, config, tp_rank)

    def _round_trip(self, args, config, tp_rank):
        page = 64
        tp_size = args.tp_size
        pool = MHATokenToKVPool(
            size=8 * page,
            page_size=page,
            dtype=torch.float16,
            head_num=2 // tp_size,
            head_dim=8,
            layer_num=3,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
            kv_cache_layout="nhd",
        )
        cache, service = self.make(
            page_size=page, pool=pool, service_config=ServiceConfig(namespace="ns")
        )
        allocator = cache.token_to_kv_pool_allocator
        params = CacheInitParams(False, cache.req_to_token_pool, allocator, page)
        storage = MooncakeStore.__new__(MooncakeStore)
        storage.store = client = _CpuMooncakeClient()
        storage.config_prefix = "test"
        storage.unified_suffixes = storage.hbm_segment = None
        storage._has_request_context_support = storage._supports_session_ids = False
        storage._use_group_semantics = storage.use_probe_key = False
        storage._replicate_config_cls = SimpleNamespace
        storage._storage_prefetch_options = SimpleNamespace(prefetch_to_memory=True)
        with (
            patch.object(mooncake_direct_linker, "device_module", torch.cpu),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_world_size", return_value=tp_size),
            patch.object(torch.distributed, "get_rank", return_value=tp_rank),
        ):
            linker = MooncakeDirectLinker(
                args,
                params,
                components={ComponentType.FULL},
                extra_config=config,
                storage=storage,
            )
        try:
            cache.init_cache_linker(linker)
            cache.write_through_threshold = 10 * page
            with (
                patch.object(
                    linker, "record_transfer_ready", return_value=TransferReady(Mock())
                ),
                patch.object(linker, "freeze_gc_once"),
            ):
                self._check_transfers(cache, service, linker, client, pool, tp_rank)
        finally:
            (cache.linker or linker).close()

    def _check_transfers(self, cache, service, linker, client, pool, tp_rank):
        page = pool.page_size
        tokens = tuple(range(1, 2 * page + 1))
        allocator = cache.token_to_kv_pool_allocator
        node = insert(cache, tokens)
        slots = node.component(ComponentType.FULL).value
        buffers = pool.k_buffer + pool.v_buffer
        expected = [
            torch.arange(len(tokens))[:, None, None].expand_as(buf[slots]).to(buf.dtype)
            + (index + 1) * 256
            for index, buf in enumerate(buffers)
        ]
        for buf, data in zip(buffers, expected, strict=True):
            buf[slots] = data

        result = self.submit(service.control, "pin", pin_payload(tokens))
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(service.control.executor.protected_tokens, len(tokens))
        before = allocator.available_size()
        lazy = transfer_payload(tokens, "gpu", "storage")
        result = self.submit(service.control, "demote", lazy)
        self.assertEqual(result.status, Status.RUNNING)
        linker.offload_queue.join()
        service.progress()
        self.assertEqual(
            service.control.registry.get(result.ref).status, Status.COMPLETED
        )
        self.assertTrue(node.external_cache_stored)
        self.assertTrue(node.demoted)
        self.assertEqual(service.control.executor.protected_tokens, 0)
        self.assertEqual(allocator.available_size(), before)
        result = self.submit(
            service.control, "demote", dict(lazy, reclaim_mode="immediate")
        )
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(allocator.available_size(), before + len(tokens))

        keys = get_storage_hash_str(RadixKey(array("q", tokens)), page_size=page)
        object_keys = [f"test_{k}_tp{tp_rank}_cp0_pp0_k" for k in keys]
        self.assertEqual(
            client.objects,
            {
                key: b"".join(
                    data[start : start + page].numpy().tobytes() for data in expected
                )
                for key, start in zip(object_keys, (0, page), strict=True)
            },
        )
        hint = transfer_payload(tokens, "storage_ssd", "storage_dram")
        result = self.submit(service.control, "prefetch", hint)
        self.assertEqual(result.status, Status.RUNNING)
        cache.linker._storage_hint_worker.shutdown()
        service.progress()
        receipt = service.control.registry.get(result.ref)
        self.assertEqual(receipt.status, Status.COMPLETED)
        self.assertEqual(client.hinted_keys, object_keys)
        self.assertEqual(allocator.available_size(), before + len(tokens))

        destination = allocator.alloc(len(tokens)).reshape(2, page).flip(0).flatten()
        for buf in buffers:
            buf.zero_()
        transfers = [PoolTransfer(PoolName.KV, keys=keys, device_indices=destination)]
        self.assertEqual(linker.lookup("restore", transfers), [1, 2])
        if linker.load_mode == "layer_wise":
            self.assertTrue(linker.load("restore", transfers))
            batch = linker.start_layer_wise_loading()
            self.assertGreaterEqual(batch, 0)
            linker.load_queue.join()
            self.assertTrue(linker.finish_layer_wise_loading(batch))
        else:
            self.assertTrue(linker.prefetch(transfers).result(timeout=5))
        for buf, data in zip(buffers, expected, strict=True):
            want = torch.zeros_like(buf)
            want[destination] = data
            torch.testing.assert_close(buf, want, rtol=0, atol=0)
        allocator.free(destination)


class TestKVControlTransfers(KVCacheTestCase):
    def make_linked(self, *, write_through=False):
        cache, service = self.make(
            page_size=2, service_config=ServiceConfig(namespace="ns")
        )
        store = _FakeLinker()
        cache.init_cache_linker(store)
        if not write_through:
            cache.write_through_threshold = 100
        self.addCleanup(cache.linker.close)
        return cache, service, store

    def demote(self, service, tokens, **kwargs):
        return self.submit(
            service.control,
            "demote",
            transfer_payload(tokens, "gpu", "storage", **kwargs),
        )

    def test_lazy_prefers_demotion_and_reaccess_clears_it(self):
        for reaccess in (None, "match", "insert"):
            with self.subTest(reaccess=reaccess):
                cache, service, store = self.make_linked()
                plain = (9, 10, 11, 12)
                tokens = (1, 2, 3, 4)
                insert(cache, plain)
                node = insert(cache, tokens)
                node.external_cache_stored = True
                cache.open_radix_session("live")
                cache.components[ComponentType.FULL].register_session_leaf("live", node)
                self.submit(service.control, "pin", pin_payload(tokens))
                result = self.demote(service, tokens)
                self.assertEqual(result.status, Status.COMPLETED)
                self.assertFalse(store.queued_offloads)
                self.assertTrue(result.public_result.preserved_scope)
                self.assertFalse(result.public_result.reclaimed_scope)
                self.assertTrue(node.demoted)
                self.assertEqual(service.control.executor.protected_tokens, 0)
                if reaccess == "match":
                    self.assertEqual(match_len(cache, tokens), 4)
                if reaccess == "insert":
                    insert(cache, tokens)
                self.assertEqual(node.demoted, reaccess is None)
                cache.evict(EvictParams(num_tokens=4))
                self.assertEqual(
                    node.evicted or match_len(cache, tokens) == 0, reaccess is None
                )
                self.assertEqual(match_len(cache, plain), 4 if reaccess is None else 0)

    def test_immediate_waits_for_linker_ack_then_frees_slots(self):
        cache, service, store = self.make_linked()
        tokens = (1, 2, 3, 4)
        node = insert(cache, tokens)
        allocator = cache.token_to_kv_pool_allocator
        before = allocator.available_size()
        result = self.demote(service, tokens, reclaim_mode="immediate")
        self.assertEqual(result.status, Status.RUNNING)
        self.assertEqual(len(store.queued_offloads), 1)
        service.progress()
        self.assertEqual(allocator.available_size(), before)
        store.completed_offloads.append(True)
        service.progress()
        result = service.control.registry.get(result.ref)
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertTrue(node.external_cache_stored)
        self.assertEqual(allocator.available_size(), before + 4)
        self.assertTrue(result.public_result.preserved_scope)
        self.assertTrue(result.public_result.reclaimed_scope)

    def test_waits_for_existing_write_and_failed_ack_preserves_gpu(self):
        cache, service, store = self.make_linked(write_through=True)
        tokens = (1, 2, 3, 4)
        node = insert(cache, tokens)
        result = self.demote(service, tokens, reclaim_mode="immediate")
        self.assertEqual(len(store.queued_offloads), 1)
        store.completed_offloads.append(False)
        service.progress()
        result = service.control.registry.get(result.ref)
        self.assertEqual(result.update.code, "offload_failed")
        self.assertEqual(match_len(cache, tokens), 4)
        self.assertEqual(node.component(ComponentType.FULL).lock_ref, 0)

    def test_immediate_reports_blocked_nodes(self):
        for code in ("active_lock", "pinned", "structural_dependency"):
            with self.subTest(code=code):
                cache, service, _ = self.make_linked()
                prefix = (1, 2)
                node = insert(cache, prefix)
                node.external_cache_stored = True
                if code == "active_lock":
                    lock = cache.inc_lock_ref(node.id).to_dec_params()
                    self.addCleanup(cache.dec_lock_ref, node.id, lock)
                elif code == "pinned":
                    self.submit(
                        service.control, "pin", pin_payload(prefix), caller="peer"
                    )
                else:
                    insert(cache, (1, 2, 3, 4))
                result = self.demote(service, prefix, reclaim_mode="immediate")
                self.assertEqual(result.status, Status.PARTIAL)
                self.assertEqual(result.public_result.blocked_scope[0].code, code)
                self.assertTrue(result.public_result.preserved_scope)
                self.assertFalse(result.public_result.reclaimed_scope)

    def prefetch(self, service):
        return self.submit(
            service.control,
            "prefetch",
            transfer_payload((1, 2, 3, 4), "storage_ssd", "storage_dram"),
        )

    def test_prefetch_queue_pressure(self):
        cache, service, store = self.make_linked()
        executor = service.control.executor
        executor.max_prefetch_backlog_ratio = 0.5
        queue = [SimpleNamespace(origin_input_ids=range(16)), SimpleNamespace()]
        executor.waiting_queue = queue
        future = Future()
        future.set_result([2])
        with (
            patch.object(store, "supports_storage_memory_prefetch", return_value=True),
            patch.object(
                cache.linker, "prefetch_to_storage_memory", return_value=(0, future)
            ) as hint,
        ):
            # The fixture has 64 KV slots. Equality is still admissible.
            queue.append(SimpleNamespace(origin_input_ids=range(16)))
            accepted = self.prefetch(service)
            self.assertEqual(accepted.status, Status.RUNNING)
            hint.assert_called_once()
            service.progress()
            self.assertEqual(
                service.control.registry.get(accepted.ref).status, Status.COMPLETED
            )
            queue.append(SimpleNamespace(origin_input_ids=[1]))
            deferred = self.prefetch(service)
            self.assertEqual(deferred.status, Status.DEFERRED)
            self.assertTrue(deferred.update.quiescent)
            self.assertEqual(deferred.update.code, "queue_pressure")
            hint.assert_called_once()
            executor.max_prefetch_backlog_ratio = None
            self.assertEqual(self.prefetch(service).status, Status.RUNNING)
            self.assertEqual(hint.call_count, 2)

    def test_one_busy_shard_defers_prefetch_on_every_rank(self):
        for local, peer in ((65, 1), (1, 65)):
            with self.subTest(local=local):
                cache, service, store = self.make_linked()
                executor = service.control.executor
                executor.waiting_queue = [
                    SimpleNamespace(origin_input_ids=range(local))
                ]
                with (
                    patch.object(
                        store, "supports_storage_memory_prefetch", return_value=True
                    ),
                    patch.object(cache.linker, "prefetch_to_storage_memory") as hint,
                    patch.object(
                        executor,
                        "all_shards_ready",
                        side_effect=lambda ready, peer=peer: ready and peer <= 64,
                    ) as vote,
                ):
                    result = self.prefetch(service)
                    vote.assert_called_once_with(local <= 64)
                    self.assertEqual(result.status, Status.DEFERRED)
                    self.assertEqual(result.update.code, "queue_pressure")
                    hint.assert_not_called()

    def test_queue_pressure_allows_pin_and_demote(self):
        cache, service, _ = self.make_linked()
        service.control.executor.waiting_queue = [
            SimpleNamespace(origin_input_ids=range(65))
        ]
        tokens = (1, 2, 3, 4)
        node = insert(cache, tokens)
        node.external_cache_stored = True
        pin = self.submit(service.control, "pin", pin_payload(tokens))
        self.assertEqual(pin.status, Status.COMPLETED)
        self.assertEqual(self.demote(service, tokens).status, Status.COMPLETED)
        self.assertTrue(node.demoted)

    def test_lookahead_retries_cold_head_without_scanning_past_window(self):
        cache, service, store = self.make_linked()
        linker = cache.linker
        executor = service.control.executor
        executor.waiting_queue = [
            SimpleNamespace(rid=rid) for rid in ("cold", "warm", "later")
        ]
        linker.hit_markers["warm"] = ExternalCacheHitMarker(["a"], 0)
        linker.hit_markers["later"] = ExternalCacheHitMarker(["b"], 0)
        with (
            patch.object(store, "supports_storage_memory_prefetch", return_value=True),
            patch.object(store, "prefetch_to_storage_memory", return_value=[1]) as hint,
            patch.object(
                linker,
                "prefetch_hit_to_storage_memory",
                wraps=linker.prefetch_hit_to_storage_memory,
            ) as promote,
        ):
            self.assertEqual(executor.prefetch_lookahead_requests, 1)
            service.progress()
            promote.assert_called_once_with("cold", max_pages=2)
            promote.reset_mock()
            executor.prefetch_lookahead_requests = 0
            service.progress()
            promote.assert_not_called()
            executor.prefetch_lookahead_requests = 2
            service.progress()
            linker.hit_markers["cold"] = ExternalCacheHitMarker(["c"], 0)
            service.progress()
            service.progress()
            linker._storage_hint_worker.shutdown()
            self.assertEqual(
                [c.args[0] for c in promote.call_args_list], ["cold", "warm", "cold"]
            )
            self.assertCountEqual(
                [c.args[0][0].keys for c in hint.call_args_list], [["a"], ["c"]]
            )

    def test_lookahead_caps_each_tail_in_whole_pages(self):
        # The fixture has 64 GPU KV tokens and two tokens per page.
        for ratio, expected in (
            (0.08, ["a", "b"]),
            (0.01, ["a"]),
            (None, ["a", "b", "c"]),
        ):
            with self.subTest(ratio=ratio):
                cache, service, store = self.make_linked()
                executor = service.control.executor
                executor.max_prefetch_lookahead_ratio = ratio
                executor.waiting_queue = [SimpleNamespace(rid="head")]
                marker = ExternalCacheHitMarker(["a", "b", "c"], 0)
                cache.linker.hit_markers["head"] = marker
                with (
                    patch.object(
                        store, "supports_storage_memory_prefetch", return_value=True
                    ),
                    patch.object(
                        store,
                        "prefetch_to_storage_memory",
                        return_value=[len(expected)],
                    ) as hint,
                ):
                    executor.maybe_prefetch_queue_head()
                    cache.linker._storage_hint_worker.shutdown()
                    self.assertEqual(hint.call_args.args[0][0].keys, expected)
                    self.assertEqual(marker.tail_hashes, ["a", "b", "c"])

    def test_lookahead_shares_hint_budget_and_releases_completed_slots(self):
        cache, service, store = self.make_linked()
        executor = service.control.executor
        executor.max_hints = 2
        executor.prefetch_lookahead_requests = 3
        executor.waiting_queue = [SimpleNamespace(rid=rid) for rid in ("bad", "a", "b")]
        rpc, first, second = Future(), Future(), Future()
        with (
            patch.object(store, "supports_storage_memory_prefetch", return_value=True),
            patch.object(
                cache.linker, "prefetch_to_storage_memory", return_value=(0, rpc)
            ),
            patch.object(
                cache.linker,
                "prefetch_hit_to_storage_memory",
                side_effect=[RuntimeError(), first, second],
            ) as promote,
        ):
            self.assertEqual(self.prefetch(service).status, Status.RUNNING)
            service.progress()
            self.assertEqual([c.args[0] for c in promote.call_args_list], ["bad", "a"])
            executor.waiting_queue.pop(0)
            service.progress()
            self.assertEqual(promote.call_count, 2)
            first.set_result([1])
            service.progress()
            promote.assert_called_with("b", max_pages=2)
            rpc.set_result([2])
            service.progress()
            self.assertFalse(service.has_background_work)
            second.set_result([1])

    def test_hit_hint_coalesces_identical_tails_across_requests(self):
        cache, _, store = self.make_linked()
        linker = cache.linker
        linker.hit_markers["empty"] = ExternalCacheHitMarker([], 0)
        linker.hit_markers["a"] = ExternalCacheHitMarker(["x", "y", "z"], 2)
        linker.hit_markers["b"] = ExternalCacheHitMarker(["x", "y"], 4)
        with (
            patch.object(store, "supports_storage_memory_prefetch", return_value=True),
            patch.object(store, "prefetch_to_storage_memory", return_value=[2]) as hint,
        ):
            self.assertIsNone(linker.prefetch_hit_to_storage_memory("missing"))
            self.assertIsNone(linker.prefetch_hit_to_storage_memory("empty"))
            self.assertIsNone(linker.prefetch_hit_to_storage_memory("a", max_pages=0))
            self.assertIsNone(linker.prefetch_hit_to_storage_memory("a", max_pages=-1))
            first = linker.prefetch_hit_to_storage_memory("a", max_pages=2)
            self.assertEqual(first.result(timeout=5), [2])
            self.assertIs(linker.prefetch_hit_to_storage_memory("b"), first)
            hint.assert_called_once()
            self.assertEqual(hint.call_args.args[0][0].keys, ["x", "y"])

    def test_hint_skips_gpu_prefix_without_allocating_or_locking(self):
        cache, service, store = self.make_linked()
        tokens = (1, 2, 3, 4, 5, 6, 7)
        key = RadixKey(array("q", tokens[:6]))
        expected = get_storage_hash_str(key, page_size=2)[1:]
        node = insert(cache, (1, 2, 9, 10))
        payload = transfer_payload(tokens, "storage_ssd", "storage_dram")
        self.assertEqual(
            self.submit(service.control, "prefetch", payload).status, Status.UNSUPPORTED
        )

        seen = []
        entered, release = threading.Event(), threading.Event()

        def hint(transfers):
            seen.extend(transfers)
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return [1, 2]

        payload["target"]["end_token"] = 6
        with (
            patch.object(store, "supports_storage_memory_prefetch", return_value=True),
            patch.object(store, "prefetch_to_storage_memory", side_effect=hint),
            patch.object(
                cache.token_to_kv_pool_allocator, "alloc", side_effect=AssertionError
            ),
            patch.object(cache, "inc_lock_ref", side_effect=AssertionError),
        ):
            try:
                result = self.submit(service.control, "prefetch", payload)
                self.assertEqual(result.status, Status.RUNNING)
                self.assertTrue(entered.wait(5))
                self.assertEqual(seen[0].keys, expected)
                self.assertIsNone(seen[0].device_indices)
                self.assertEqual(node.component(ComponentType.FULL).lock_ref, 0)
                service.progress()
                self.assertEqual(
                    service.control.registry.get(result.ref).status, Status.RUNNING
                )
            finally:
                release.set()
            cache.linker._storage_hint_worker.shutdown()
        with patch.object(
            service.control.executor,
            "shard_values",
            side_effect=lambda local: [local, (2, [1])],
        ):
            service.progress()
        receipt = service.control.registry.get(result.ref).public_result
        self.assertFalse(receipt.ready_scope)
        coverage = receipt.hinted_scope[0].coverage
        self.assertEqual((coverage.start_token, coverage.end_token), (2, 4))

    def test_compressed_prefix_hint_hashes_off_owner_and_coalesces(self):
        cache, _, store = self.make_linked()
        insert(cache, (1, 2, 9, 10))
        tokens = (1, 2, 3, 4, 5, 6)
        expected = get_storage_hash_str(RadixKey(array("q", tokens)), page_size=2)[1:]
        owner = threading.get_ident()
        worker_ids, probes = [], []
        entered, release = threading.Event(), threading.Event()

        def hash_on_worker(*args, **kwargs):
            worker_ids.append(threading.get_ident())
            return get_storage_hash_str(*args, **kwargs)

        def hint(transfers):
            probes.append(transfers[0].keys)
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return [1, 2]

        def submit():
            return cache.linker.prefetch_to_storage_memory(RadixKey(array("q", tokens)))

        with (
            patch.object(store, "supports_storage_memory_prefetch", return_value=True),
            patch.object(store, "prefetch_to_storage_memory", side_effect=hint),
            patch(
                "sglang.srt.mem_cache.unified_cache.unified_cache_linker.get_storage_hash_str",
                side_effect=hash_on_worker,
            ),
        ):
            try:
                start, first = submit()
                self.assertTrue(entered.wait(5))
                duplicate_start, duplicate = submit()
            finally:
                release.set()
            self.assertEqual((start, duplicate_start), (2, 2))
            self.assertEqual(first.result(timeout=5), [1, 2])
            self.assertEqual(duplicate.result(timeout=5), [1, 2])
            self.assertEqual(submit()[1].result(timeout=5), [1, 2])
            self.assertEqual(probes, [expected])
            self.assertEqual(len(worker_ids), 1)
            self.assertNotEqual(worker_ids[0], owner)

    def test_mooncake_hint_probes_expanded_keys_with_official_options(self):
        try:
            from mooncake.store import ExistOptions
        except ImportError:
            options = SimpleNamespace(prefetch_to_memory=True)
        else:
            options = ExistOptions()
            options.prefetch_to_memory = True
        probes = []

        def exists(keys, *, options):
            probes.append((keys, options.prefetch_to_memory))
            return [1, 0]

        store = MooncakeStore.__new__(MooncakeStore)
        store._storage_prefetch_options = options
        store.store = SimpleNamespace(batch_is_exist=exists)
        store.use_probe_key = False
        store.mem_pool_host = SimpleNamespace(kv_buffer=None)
        store._get_hybrid_page_component_keys = lambda keys, transfer: (
            [f"{k}:rank1" for k in keys],
            1,
        )
        store._tag_keys = lambda keys: [f"ns:{k}" for k in keys]
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.storage = store
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers: transfers
        )
        transfers = [PoolTransfer(name=PoolName.KV, keys=["a", "b"])]
        self.assertTrue(linker.supports_storage_memory_prefetch())
        self.assertEqual(linker.prefetch_to_storage_memory(transfers), [1])
        self.assertEqual(probes, [(["ns:a:rank1", "ns:b:rank1"], True)])
        store._storage_prefetch_options = None
        self.assertFalse(linker.supports_storage_memory_prefetch())
        self.assertIsNone(linker.prefetch_to_storage_memory(transfers))


if __name__ == "__main__":
    unittest.main()
