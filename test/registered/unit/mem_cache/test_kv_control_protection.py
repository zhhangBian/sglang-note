# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import msgspec
from sglang.srt.managers.kv_control.contracts import Status
from sglang.srt.managers.kv_control.service import ServiceConfig
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from test_kv_control_cache import KVCacheTestCase, insert, match_len, target

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def pin_payload(tokens=(1, 2, 3, 4), **overrides):
    return (
        dict(
            target=msgspec.to_builtins(target(tokens)),
            location={"tier": "gpu"},
            mode="acquire",
            claim_id="pin",
            revision=1,
            ttl_seconds=4,
        )
        | overrides
    )


class TestKVControlProtection(KVCacheTestCase):
    def make_owner(self, **kwargs):
        return self.make(service_config=ServiceConfig(namespace="ns"), **kwargs)

    def test_pin_inside_compressed_node_charges_only_the_prefix(self):
        cache, service = self.make_owner(page_size=2)
        tokens = tuple(range(1, 21))
        insert(cache, tokens)
        prefix = tokens[:8]
        result = self.submit(service.control, "pin", pin_payload(prefix))
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(service.control.executor.protected_tokens, len(prefix))
        self.assertEqual(cache.evict(EvictParams(num_tokens=64)).num_tokens_evicted, 12)
        self.assertEqual(match_len(cache, tokens), len(prefix))

    def test_overlapping_claims_survive_split_and_session_close_until_expiry(self):
        cache, service = self.make_owner(page_size=2)
        full = ComponentType.FULL
        leaf = insert(cache, (1, 2, 3, 4))
        result = self.submit(service.control, "pin", pin_payload())
        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(cache.evictable_size(), 0)
        self.assertEqual(leaf.component(full).lock_ref, 0)
        self.submit(service.control, "pin", pin_payload(), caller="other")
        self.assertEqual(service.control.executor.protected_tokens, 4)

        other_leaf = insert(cache, (1, 2, 9, 10))
        cache.open_radix_session("pin")
        cache.release_radix_session("pin")
        self.assertEqual(leaf.parent.component(full).pin_ref, 2)
        self.assertEqual(leaf.component(full).pin_ref, 2)
        self.assertEqual(other_leaf.component(full).pin_ref, 0)
        self.assertEqual(cache.evict(EvictParams(num_tokens=64)).num_tokens_evicted, 2)
        self.assertEqual(match_len(cache, (1, 2, 3, 4)), 4)
        self.clock.now += 4
        service.progress()
        self.assertEqual(service.control.executor.protected_tokens, 0)
        self.assertEqual(
            service.control.executor.protection.get(
                caller_id="router", claim_id="pin"
            ).state,
            "expired",
        )
        self.assertEqual(cache.evict(EvictParams(num_tokens=64)).num_tokens_evicted, 4)

    def test_gpu_cap_and_priority_negotiation(self):
        cache, service = self.make_owner(session=False)
        first, second = tuple(range(1, 17)), (99, 98)
        insert(cache, first)
        insert(cache, second)
        self.assertEqual(
            self.submit(service.control, "pin", pin_payload(first)).status,
            Status.COMPLETED,
        )
        reject = self.submit(
            service.control, "pin", pin_payload(second, claim_id="other")
        )
        self.assertEqual(reject.update.code, "capacity")
        self.assertEqual(service.control.executor.protected_tokens, 16)
        for request in ({"priority": 1}, {"required_protection": "eviction_priority"}):
            self.assertEqual(
                self.submit(
                    service.control, "pin", pin_payload(second, **request)
                ).status,
                Status.UNSUPPORTED,
            )

    def test_remote_capacity_rejection_precedes_local_commit(self):
        cache, service = self.make_owner()
        leaf = insert(cache, (1, 2, 3, 4))

        def gather(verdicts, local, **kwargs):
            verdicts[:] = [local, ("capacity", "Remote GPU PIN budget exceeded")]

        with (
            patch.object(service, "tp_group", object()),
            patch.object(service, "tp_size", 2),
            patch("torch.distributed.all_gather_object", side_effect=gather),
        ):
            result = self.submit(service.control, "pin", pin_payload())
        self.assertEqual(result.update.code, "capacity")
        self.assertEqual(leaf.component(ComponentType.FULL).pin_ref, 0)
        self.assertIsNone(service.next_deadline)

    def test_renew_release_and_replay_keep_lease_revision(self):
        cache, service = self.make_owner()
        insert(cache, (1, 2, 3, 4))
        acquired = self.submit(service.control, "pin", pin_payload(), message="acquire")
        self.clock.now += 2
        self.submit(service.control, "pin", pin_payload(mode="renew", revision=2))
        self.assertEqual(service.next_deadline, self.clock.now + 4)
        self.assertEqual(
            self.submit(service.control, "pin", pin_payload(), message="acquire").ref,
            acquired.ref,
        )
        self.submit(
            service.control,
            "pin",
            pin_payload(mode="release", revision=3, ttl_seconds=None),
        )
        late = self.submit(
            service.control, "pin", pin_payload(mode="renew", revision=2)
        )
        self.assertEqual(late.update.code, "stale_revision")
        self.assertEqual(cache.evictable_size(), 4)


if __name__ == "__main__":
    unittest.main()
