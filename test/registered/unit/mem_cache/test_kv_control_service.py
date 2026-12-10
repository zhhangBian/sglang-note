# SPDX-License-Identifier: Apache-2.0

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sglang.srt.managers.io_struct import KVControlReqInput
from sglang.srt.managers.kv_control.http import install_kv_control_routes
from sglang.srt.managers.kv_control.service import (
    KVControlService,
    ServiceConfig,
    dispatch,
    parse_config,
    scheduler_control_handler,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.utils.auth import add_api_key_middleware
from sglang.test.ci.ci_register import register_cpu_ci
from test_kv_control_cache import KVCacheTestCase, insert
from test_kv_control_protection import pin_payload

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestKVControlService(KVCacheTestCase):
    def make_owner(self):
        return self.make(service_config=ServiceConfig(namespace="ns"))

    def test_reset_rotates_epoch_and_clears_gpu_claims(self):
        cache, service = self.make_owner()
        insert(cache, (1, 2, 3, 4))
        before = service.capabilities()
        context = service.control.context("router")
        self.submit(service.control, "pin", pin_payload())
        cache.reset()
        service.reset_after_cache_flush()
        after = service.capabilities()
        self.assertNotEqual(before["engine_epoch"], after["engine_epoch"])
        self.assertGreater(
            after["cache_watermark"].generation, before["cache_watermark"].generation
        )
        self.assertEqual(service.control.executor.protected_tokens, 0)
        self.assertEqual(
            dispatch(
                service, {"kind": "capacity", "context": msgspec.to_builtins(context)}
            )["error"]["code"],
            "stale_epoch",
        )

    def test_idle_wait_stops_at_lease_deadline(self):
        cache, service = self.make_owner()
        insert(cache, (1, 2, 3, 4))
        self.submit(service.control, "pin", pin_payload(ttl_seconds=0.25))
        sleeper = Mock()
        with patch("sglang.srt.managers.kv_control.service.time.monotonic", self.clock):
            service.sleep_on_idle(sleeper)
        sleeper.maybe_sleep.assert_called_once_with(timeout_ms=250)

    def test_tp_receiver_uses_ingress_clock_on_all_ranks(self):
        service = SimpleNamespace(has_background_work=True, tp_time=None)
        wire = []
        ranks = SimpleNamespace(tp_rank=0, pp_rank=0)

        def broadcast(requests, local):
            if ranks.tp_rank == 0:
                wire[:] = requests
            return list(wire)

        receiver = SimpleNamespace(
            _pull_raw_reqs=lambda: [],
            rust_server_mode=False,
            input_blocker=None,
            mm_receiver=None,
            kv_control=service,
            _broadcast_reqs_across_ranks=broadcast,
            unwrap_pickle_wrapper=lambda requests: None,
            _apply_mm_receiver=lambda requests: requests,
        )
        path = SchedulerRequestReceiver.__module__
        with (
            patch(f"{path}.get_parallel", return_value=ranks),
            patch(f"{path}.time.monotonic", return_value=230.0) as clock,
        ):
            self.assertEqual(
                SchedulerRequestReceiver._recv_and_broadcast(receiver, None), []
            )
            ranks.tp_rank = 1
            service.tp_time = None
            self.assertEqual(
                SchedulerRequestReceiver._recv_and_broadcast(receiver, None), []
            )
        clock.assert_called_once()
        self.assertEqual(service.tp_time, 230.0)

    def test_invalid_prefetch_limits(self):
        for field, values in (
            (
                "max_prefetch_backlog_ratio",
                (-0.1, 64.1, float("nan"), float("inf"), -float("inf")),
            ),
            (
                "max_prefetch_lookahead_ratio",
                (-0.1, 0.0, 1.1, float("nan"), float("inf"), -float("inf")),
            ),
            ("prefetch_lookahead_requests", (-1, 17, 1.5, None)),
        ):
            for value in values:
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaises(ValueError),
                ):
                    parse_config({"namespace": "ns", "cache_limits": {field: value}})

    def test_live_queue_after_reset_does_not_keep_scheduler_awake(self):
        cache = Mock()
        executor = cache.create_kv_control_executor.return_value
        executor.capabilities.return_value = {"reason": None}
        queue = []
        config = parse_config(
            {
                "namespace": "ns",
                "cache_limits": {
                    "max_prefetch_backlog_ratio": None,
                    "max_prefetch_lookahead_ratio": None,
                    "prefetch_lookahead_requests": 16,
                },
            }
        )
        service = KVControlService(cache, config, waiting_queue=queue)
        service.progress()
        executor.maybe_prefetch_queue_head.assert_not_called()
        rebound = Mock()
        cache.create_kv_control_executor.return_value = rebound
        service.reset_after_cache_flush()
        queue.append(object())
        service.progress()
        rebound.maybe_prefetch_queue_head.assert_called_once_with()
        self.assertIs(rebound.waiting_queue, queue)
        self.assertIsNone(rebound.max_prefetch_backlog_ratio)
        self.assertIsNone(rebound.max_prefetch_lookahead_ratio)
        self.assertEqual(rebound.prefetch_lookahead_requests, 16)
        self.assertFalse(service.has_pending)
        self.assertFalse(service.has_background_work)
        sleeper = Mock()
        service.sleep_on_idle(sleeper)
        sleeper.maybe_sleep.assert_called_once_with()

    def test_ratio_config_has_closed_unit_interval(self):
        self.assertEqual(parse_config({"namespace": "ns"}).max_pinned_gpu_ratio, 0.25)
        for value in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_config({"namespace": "ns", "max_pinned_gpu_ratio": value})

    def test_valid_lookahead_ratios(self):
        for ratio in (0.125, 1.0):
            limits = {"max_prefetch_lookahead_ratio": ratio}
            config = parse_config({"namespace": "ns", "cache_limits": limits})
            self.assertEqual(config.cache_limits.max_prefetch_lookahead_ratio, ratio)

    def test_http_capabilities_submit_query_and_conflict(self):
        cache, service = self.make_owner()
        insert(cache, (1, 2, 3, 4))

        async def control(command):
            return scheduler_control_handler(
                service, KVControlReqInput(request_id="http", command=command)
            ).result

        app = FastAPI()
        install_kv_control_routes(app, lambda: SimpleNamespace(kv_control=control))
        add_api_key_middleware(app, get_keys=lambda: ("user-key", "admin-key"))

        async def request():
            async with AsyncClient(
                transport=ASGITransport(app), base_url="http://engine"
            ) as client:
                client.headers["Authorization"] = "Bearer user-key"
                denied = await client.get("/v1/kv/capabilities")
                self.assertEqual(denied.status_code, 401)
                denied = await client.post(
                    "/v1/kv/control", json={"kind": "capabilities"}
                )
                self.assertEqual(denied.status_code, 401)
                client.headers["Authorization"] = "Bearer admin-key"
                response = await client.get("/v1/kv/capabilities")
                self.assertEqual(response.status_code, 200)
                caps = response.json()["data"]["public_protocol"]
                self.assertEqual(
                    caps["pin_protections"],
                    [{"tier": "gpu", "condition": "eviction_exclusion"}],
                )
                self.assertNotIn("sglang.prefetch", caps["actions"])
                context = msgspec.to_builtins(service.control.context("router"))
                command = {
                    "kind": "submit",
                    "context": context,
                    "envelope": {
                        "protocol_version": "0.1",
                        "message_id": "pin-message",
                        "actions": [
                            {
                                "action_type": "sglang.pin",
                                "action_id": "pin",
                                "action_version": "1.0",
                                "payload": pin_payload(),
                            }
                        ],
                    },
                }
                response = await client.post("/v1/kv/control", json=command)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    response.json()["data"]["results"][0]["update"]["status"],
                    "completed",
                )
                replay = await client.post("/v1/kv/control", json=command)
                self.assertTrue(replay.json()["data"]["replayed"])
                self.clock.now += 4
                queried = await client.post(
                    "/v1/kv/control",
                    json={
                        "kind": "query",
                        "context": context,
                        "message_id": "pin-message",
                        "include_claim_id": "pin",
                    },
                )
                self.assertEqual(queried.json()["data"]["claim"]["state"], "expired")
                command["envelope"]["actions"][0]["payload"]["ttl_seconds"] = 10
                conflict = await client.post("/v1/kv/control", json=command)
                self.assertEqual(conflict.status_code, 409)

        asyncio.run(request())


if __name__ == "__main__":
    unittest.main()
