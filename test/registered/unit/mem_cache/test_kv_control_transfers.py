# SPDX-License-Identifier: Apache-2.0

import threading
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
from sglang.srt.managers.kv_control.contracts import Status
from sglang.srt.managers.kv_control.service import ServiceConfig
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.test.ci.ci_register import register_cpu_ci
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
        from sglang.srt.mem_cache.hicache_storage import PoolTransfer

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
