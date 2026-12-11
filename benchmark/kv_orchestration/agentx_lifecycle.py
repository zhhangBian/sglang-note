"""Offline AIPerf experiment hook and out-of-band Router lifecycle driver."""

import argparse
import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache
import signal
import socket
import time

import aiohttp

AUTH_HEADER = "x-kv-control-authorization"
SOCKET_ENV = "TOKENCAKE_AGENTX_EVENTS"
CONFIG_ENV = "TOKENCAKE_AGENTX_CONTROL"
MODE_ENV = "TOKENCAKE_AGENTX_ACTIONS"
MODES = {
    "none": frozenset(),
    "pin": frozenset({"pin"}),
    "prefetch": frozenset({"prefetch"}),
    "demote": frozenset({"demote"}),
    "pin_prefetch": frozenset({"pin", "prefetch"}),
    "all": frozenset({"pin", "prefetch", "demote"}),
}
PIN_SECONDS = 2
IDLE_SECONDS = 5
GPU_PRESSURE = 0.85
# The launcher gives the observer 45 seconds to exit.
DRAIN_SECONDS = 40
DRAIN_POLL_SECONDS = 1

_sender = None
_authorization = None


def identity(request):
    # IDs restart per phase. The pinned scenario has warmup then profiling
    # and can keep the same correlation ID across the handoff.
    phase = (int(request.credit_phase == "profiling") << 12) + (
        request.phase_index or 0
    )
    revision = (phase << 32) + (request.credit_num + 1) * 8
    return {
        "session_id": request.x_correlation_id,
        "incarnation": "replay",
        "branch_id": "main",
        "revision": revision,
        "branch_revision": revision,
        "request_id": request.x_request_id,
        "request_incarnation": "once",
    }


def observation(request, kind):
    return {
        "kind": kind,
        "context": identity(request),
        "root": request.root_correlation_id,
        "parent": request.parent_correlation_id,
        "phase": str(request.phase_kind),
        "unix_ns": time.time_ns(),
    }


def emit(value):
    global _sender
    if SOCKET_ENV not in os.environ:
        return
    if _sender is None:
        _sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        _sender.setblocking(False)
    try:
        _sender.sendto(
            json.dumps(value, separators=(",", ":")).encode(), os.environ[SOCKET_ENV]
        )
    except OSError as error:
        # Datagram backpressure must not delay inference. The parent run uses
        # the dispatch/completion counts to reject incomplete observations.
        print(f"AgentX lifecycle observation dropped: {error.strerror}", flush=True)


def observe_phase(kind, config, clock):
    timestamp = {
        "phase_start": clock.started_at_ns,
        "phase_send_complete": clock.sending_complete_at_ns,
        "phase_complete": clock.complete_at_ns,
    }[kind]
    emit(
        {
            "kind": kind,
            "phase": str(config.phase_kind or config.phase),
            "unix_ns": timestamp,
            "cancelled": clock.was_cancelled,
            "drain_timed_out": clock.grace_period_triggered,
        }
    )


@lru_cache(maxsize=1)
def budgets():
    return json.loads(Path(os.environ["AGENTX_BUDGETS"]).read_bytes())


def prepare(request, payload):
    """Insert only Router metadata, also for mmap's pre-encoded JSON bytes."""
    global _authorization
    if SOCKET_ENV not in os.environ:
        return payload
    key = (request.cache_bust_marker or "").strip()
    key = key or request.root_correlation_id or request.x_correlation_id
    # Block any output-budget override before transport, including warmup.
    import orjson

    expected = budgets()[request.source_trace_id][str(request.source_outer_idx)][
        str(request.source_inner_idx)
    ]
    body = orjson.loads(payload)
    limits = [body[k] for k in ("max_completion_tokens", "max_tokens") if k in body]
    if limits != [expected]:
        raise ValueError(
            f"AgentX wire budget differs from source: {request.x_request_id}"
        )
    event = observation(request, "dispatch")
    event.update(
        output_budget=expected,
        trace=request.source_trace_id,
        outer_idx=request.source_outer_idx,
        inner_idx=request.source_inner_idx,
        turn_idx=request.turn_index,
        tree_key=key,
        payload_sha256=hashlib.sha256(payload).hexdigest(),
    )
    emit(event)
    request.endpoint_headers["x-sgl-routing-key"] = key
    mode = os.environ[MODE_ENV]
    if mode == "none":
        return payload
    if "prefetch" in MODES[mode]:
        if _authorization is None:
            _authorization = (
                "Bearer "
                + json.loads(Path(os.environ[CONFIG_ENV]).read_bytes())[
                    "control_bearer"
                ]
            )
        request.endpoint_headers[AUTH_HEADER] = _authorization
    # Appending an object field avoids parsing/copying the complete prompt
    # into Python objects on the mmap path. orjson always emits compact JSON.
    payload = payload.rstrip()
    if not payload.startswith(b"{") or not payload.endswith(b"}"):
        raise ValueError("AgentX Chat payload must be a JSON object")
    from orjson import dumps

    separator = b"" if payload == b"{}" else b","
    return payload[:-1] + separator + b'"kv_context":' + dumps(identity(request)) + b"}"


_started = set()


async def prepare_wire(request, payload):
    # pr6-7 discards routed observations until task_started has been accepted.
    # Multiple AIPerf workers use the same idempotent start event for this task.
    session = request.x_correlation_id
    if os.environ[MODE_ENV] != "none" and session not in _started:
        task = {"session_id": session, "incarnation": "replay"}
        command = dict(task=task, event="task_started", revision=0, event_id="start")
        bearer = json.loads(Path(os.environ[CONFIG_ENV]).read_bytes())["control_bearer"]
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=20)
        ) as client:
            async with client.post(
                os.environ["AGENTX_ROUTER"] + "/v1/kv/session/events",
                headers={"Authorization": "Bearer " + bearer},
                json=command,
            ) as r:
                reply = await r.json()
                emit(
                    dict(kind="control", request=command, status=r.status, reply=reply)
                )
                if not reply.get("success") or reply["data"]["state"] != "active":
                    raise RuntimeError(f"Router refused AgentX task start: {session}")
        _started.add(session)
    return prepare(request, payload)


def finished(request, record):
    # The Router-only header must not escape via AIPerf record export.
    request.endpoint_headers.pop(AUTH_HEADER, None)
    if SOCKET_ENV not in os.environ:
        return
    event = observation(request, "completion")
    event.update(
        final=request.is_final_turn,
        cancelled=record.was_cancelled,
        successful=record.valid and not record.was_cancelled,
    )
    emit(event)


def install(source, destination):
    """Copy one pinned source module and hook it, leaving the harness intact."""
    src = source.read_text()
    old_send = "            payload=wire_payload,"
    old_finish = "        # Redact sensitive headers on the request_info"
    old_import = "from aiperf.common.enums import RequestContentType"
    for pattern in (old_send, old_finish, old_import):
        if src.count(pattern) != 1:
            raise ValueError(f"Unexpected pinned InferenceClient source: {pattern!r}")
    src = src.replace(old_import, "import agentx_lifecycle\n\n" + old_import)
    src = src.replace(
        old_send,
        "            payload=await agentx_lifecycle.prepare_wire(request_info, wire_payload),",
    )
    src = src.replace(
        old_finish,
        "        agentx_lifecycle.finished(request_info, record)\n" + old_finish,
    )
    destination.write_text(src)


@dataclass
class Task:
    context: dict
    running: bool = True
    terminal: bool = False
    intents: set[str] = field(default_factory=set)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def key(self):
        return {k: self.context[k] for k in ("session_id", "incarnation")}


class Lifecycle:
    def __init__(self, session, base_url, mode, workers, journal):
        self.session = session
        self.base_url = base_url
        self.actions = MODES[mode]
        self.workers = workers
        self.journal = journal
        self.tasks = {}
        self.pending = set()
        self.occupancy = ()
        self.closing = False

    def write(self, **value):
        self.journal.write(json.dumps({"observer_ns": time.time_ns(), **value}) + "\n")
        self.journal.flush()

    async def api(self, path, **value):
        try:
            async with self.session.post(self.base_url + path, json=value) as response:
                reply = await response.json(content_type=None)
                self.write(
                    kind="control", request=value, status=response.status, reply=reply
                )
                return reply
        except (aiohttp.ClientError, TimeoutError, ValueError) as error:
            self.write(kind="control_error", request=value, error=type(error).__name__)
            return {}

    async def event(self, task, context, name, offset, **payload):
        reply = await self.api(
            "/v1/kv/session/events",
            task=task.key,
            event=name,
            event_id=context["request_id"] + "-" + name,
            revision=context["revision"] + offset,
            **payload,
        )

        if name in {"task_finished", "task_cancelled"}:
            if not reply.get("success"):
                self.write(kind="cleanup_error", task=task.key, event=name)
            for item in (reply.get("data") or {}).get("intents", []):
                task.intents.add(item["intent_id"])
        return reply

    async def reap(self, task, *, refresh=True):
        for intent in list(task.intents):
            params = {"task": task.key, "message_id": intent}
            view = await self.api("/v1/kv/control", kind="cancel", **params)
            if refresh:
                view = await self.api("/v1/kv/control", kind="query", **params)
            if view.get("success") and view.get("data", {}).get("quiescent") is True:
                result = await self.api("/v1/kv/control", kind="ack", **params)
                if result.get("success"):
                    task.intents.remove(intent)

    def spawn(self, coro):
        task = asyncio.create_task(coro)
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)
        return task

    def receive(self, value):
        self.write(**value)
        if not self.actions or value["kind"] not in {"dispatch", "completion"}:
            return
        context = value["context"]
        name = context["session_id"]
        if value["kind"] == "dispatch":
            task = self.tasks.setdefault(name, Task(context))
            task.context = context
            task.running = True
            task.terminal = False
            return
        task = self.tasks.get(name)
        if task is None or task.context != context:
            self.write(kind="completion_without_dispatch", context=context)
            return
        task.running = False
        task.terminal = value["final"] or value["cancelled"] or not value["successful"]
        self.spawn(self.complete(task, context, value))

    async def complete(self, task, context, value):
        async with task.lock:
            if task.context != context:
                # The corresponding prefix is no longer the latest. Do not
                # retain it on behalf of the already resumed request.
                await self.unbind(task, context)
                return
            await self.reap(task)
            if task.context == context and task.terminal:
                end = (
                    "task_finished"
                    if value["final"] and value["successful"]
                    else "task_cancelled"
                )
                await self.event(task, context, end, 3)
                await self.reap(task)
                return
            if not self.closing and task.context == context and "pin" in self.actions:
                intent = context["request_id"] + "-pin"
                reply = await self.api(
                    "/v1/kv/control",
                    kind="submit",
                    task=task.key,
                    message_id=intent,
                    action="sglang.pin",
                    location={"tier": "gpu"},
                    mode="acquire",
                    claim_id=intent,
                    revision=1,
                    ttl_seconds=PIN_SECONDS,
                    required_protection="eviction_exclusion",
                    target={
                        "kind": "request",
                        "request_id": context["request_id"],
                        "request_incarnation": context["request_incarnation"],
                    },
                )
                if reply.get("success"):
                    task.intents.add(intent)
            await self.unbind(task, context)
            if not self.closing and task.context == context:
                self.spawn(self.idle(task, context, value["unix_ns"]))

    async def unbind(self, task, context):
        # If the next inference already advanced the revision, the Router
        # rejects the stale completion. Finish the whole task at observed end.
        await self.event(
            task,
            context,
            "request_finished",
            1,
            request_id=context["request_id"],
            request_incarnation=context["request_incarnation"],
        )

    async def idle(self, task, context, done_ns):
        elapsed = (time.time_ns() - done_ns) / 1e9
        await asyncio.sleep(max(0, IDLE_SECONDS - elapsed))
        async with task.lock:
            if self.closing or task.context != context or task.running or task.terminal:
                return
            await self.reap(task)
            if self.closing or task.context != context or task.running:
                return
            # On a multi-worker deployment require pressure on each worker
            # because the dispatch event does not include the chosen worker.
            if (
                "demote" in self.actions
                and self.occupancy
                and min(self.occupancy) >= GPU_PRESSURE
            ):
                reply = await self.event(
                    task,
                    context,
                    "tool_wait",
                    2,
                    pressure=True,
                    target={"kind": "branch", "branch_id": context["branch_id"]},
                    allow_partial=True,
                    reclaim_mode="lazy",
                )
                if reply.get("success"):
                    task.intents.add(context["request_id"] + "-tool_wait")

    async def sample_pressure(self):
        while True:
            values = []
            for url in self.workers:
                try:
                    async with self.session.get(url + "/metrics") as response:
                        text = await response.text()
                    metrics = {}
                    for row in text.splitlines():
                        name = row.split("{", 1)[0].split(" ", 1)[0]
                        if name in {
                            "sglang:kv_available_tokens",
                            "sglang:max_total_num_tokens",
                        }:
                            metrics[name] = float(row.split()[-1])
                    values.append(
                        1
                        - metrics["sglang:kv_available_tokens"]
                        / metrics["sglang:max_total_num_tokens"]
                    )
                except (
                    aiohttp.ClientError,
                    TimeoutError,
                    KeyError,
                    ValueError,
                    ZeroDivisionError,
                ):
                    values = []
                    break
            self.occupancy = tuple(values)
            self.write(kind="gpu_pressure", occupancy=values)
            await asyncio.sleep(2)

    async def cleanup(self):
        self.closing = True

        async def close(task):
            async with task.lock:
                if not task.terminal:
                    await self.event(task, task.context, "task_cancelled", 7)
                while task.intents:
                    # The Router polls releases in the background. Its cancel
                    # receipt exposes the current state without waiting for a
                    # new Worker poll as a foreground query would.
                    await self.reap(task, refresh=False)
                    if task.intents:
                        await asyncio.sleep(DRAIN_POLL_SECONDS)

        deadline = asyncio.timeout(DRAIN_SECONDS)
        try:
            async with deadline:
                if self.pending:
                    await asyncio.gather(*self.pending, return_exceptions=True)
                await asyncio.gather(*(close(task) for task in self.tasks.values()))
        finally:
            self.write(
                kind="drained",
                timed_out=deadline.expired(),
                unacknowledged=sum(len(t.intents) for t in self.tasks.values()),
            )


async def serve(args):
    headers = {}
    if args.mode != "none":
        headers["Authorization"] = (
            "Bearer " + json.loads(args.config.read_bytes())["control_bearer"]
        )
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    loop.add_signal_handler(signal.SIGTERM, stop.set)
    loop.add_signal_handler(signal.SIGINT, stop.set)
    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock,
        args.journal.open("x") as file,
    ):
        sock.bind(args.socket)
        os.chmod(args.socket, 0o600)
        sock.setblocking(False)
        async with aiohttp.ClientSession(
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=8),
            connector=aiohttp.TCPConnector(limit=32),
        ) as client:
            run = Lifecycle(client, args.router, args.mode, args.worker, file)

            async def consume():
                while True:
                    run.receive(json.loads(await loop.sock_recv(sock, 8192)))

            receiver = asyncio.create_task(consume())
            stopping = asyncio.create_task(stop.wait())
            pressure = (
                asyncio.create_task(run.sample_pressure())
                if "demote" in run.actions
                else None
            )
            await asyncio.wait(
                (stopping, receiver), return_when=asyncio.FIRST_COMPLETED
            )
            if receiver.done():
                await receiver
            receiver.cancel()
            if pressure:
                pressure.cancel()
            await asyncio.gather(
                receiver, *([pressure] if pressure else []), return_exceptions=True
            )
            run.closing = True
            while True:
                try:
                    run.receive(json.loads(sock.recv(8192)))
                except BlockingIOError:
                    break
            await run.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--router", required=True)
    parser.add_argument("--worker", action="append", default=[])
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--journal", type=Path, required=True)
    asyncio.run(serve(parser.parse_args()))


if __name__ == "__main__":
    main()
