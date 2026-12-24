#!/usr/bin/env python3
"""Controlled Offline RL Rollout replay driver (passive & bidirectional feedback).

Replays P prompt groups x G parallel multi-turn trajectories per RL step with
realistic sandbox/tool wait times, early-stop trajectories, and explicit
weight_update step boundaries.

Dispatch modes:
  - passive:  Dispatches all P x G trajectories subject only to --max-concurrency;
              ignores Router feedback headers.
  - feedback: Reads optional piggybacked `x-kv-orchestrator-feedback` JSON header
              returned by TokenOrchestrator Router on every response and performs
              cache-aware group dispatch:
                * prioritizes groups whose shared prefix is reported hot in L2;
                * throttles admission of cold prompt groups under L2/L3 pressure;
                * sends `early_stop` / `session_finished` lifecycle events;
                * signals `suppress_l3_write` near step drain when remaining
                  active trajectories fit inside L1/L2 capacity.
              If the Router does not emit the feedback header, cleanly degrades
              to passive group scheduling without error.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Any


FEEDBACK_HEADER = "x-kv-orchestrator-feedback"
CLUSTER_STATE_HEADER = "x-kv-cluster-state"
HOT_PREFIXES_HEADER = "x-kv-hot-prefixes"
SESSION_ADVICE_HEADER = "x-kv-session-advice"
ROUTING_KEY_HEADER = "x-sgl-routing-key"
AUTH_HEADER = "x-kv-control-authorization"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


L3_CONGESTION_MAP = {"low": 0.2, "moderate": 0.55, "high": 0.9}


def should_admit_cold_group(
    feedback: FeedbackState,
    l2_high_water: float,
    l3_admit_threshold: float,
) -> bool:
    """Return True only when live Router feedback reports healthy L2 and L3 headroom."""
    return (
        feedback.recommended_dispatch == "normal"
        and feedback.l2_utilization < l2_high_water
        and feedback.l3_congestion < l3_admit_threshold
    )


@dataclass
class FeedbackState:
    hot_prefixes: set[str] = field(default_factory=set)
    l2_utilization: float = 0.0
    l3_congestion: float = 0.0
    t_io_queue_s: float = 0.0
    evicted_sessions: set[str] = field(default_factory=set)
    recommended_dispatch: str = "normal"  # "normal" | "hot_only" | "throttle"
    last_update_ns: int = 0
    seen_headers: int = 0

    def update(self, raw_header: str | None) -> None:
        if not raw_header:
            return
        try:
            data = json.loads(raw_header)
        except json.JSONDecodeError:
            return
        if not isinstance(data, dict):
            return
        self.seen_headers += 1
        self.last_update_ns = time.time_ns()
        if "hot_prefixes" in data and isinstance(data["hot_prefixes"], list):
            self.hot_prefixes = {str(x) for x in data["hot_prefixes"]}
        if "l2_utilization" in data:
            self.l2_utilization = float(data["l2_utilization"])
        if "l3_congestion" in data:
            raw_l3 = data["l3_congestion"]
            if isinstance(raw_l3, str):
                self.l3_congestion = L3_CONGESTION_MAP.get(raw_l3.lower(), 0.0)
            else:
                self.l3_congestion = float(raw_l3)
        if "t_io_queue_s" in data:
            self.t_io_queue_s = float(data["t_io_queue_s"])
        if "evicted_sessions" in data and isinstance(data["evicted_sessions"], list):
            self.evicted_sessions.update(str(x) for x in data["evicted_sessions"])
        if "recommended_dispatch" in data:
            self.recommended_dispatch = str(data["recommended_dispatch"])

    def update_from_headers(self, headers: Any) -> None:
        """Accept either unified JSON feedback header or split X-KV-* headers."""
        if headers is None:
            return
        self.update(headers.get(FEEDBACK_HEADER))
        cluster_raw = headers.get(CLUSTER_STATE_HEADER)
        hot_raw = headers.get(HOT_PREFIXES_HEADER)
        advice_raw = headers.get(SESSION_ADVICE_HEADER)
        if cluster_raw:
            self.update(cluster_raw)
        if hot_raw:
            try:
                parsed = json.loads(hot_raw)
                if isinstance(parsed, list):
                    self.hot_prefixes = {str(x) for x in parsed}
                    self.seen_headers += 1
                    self.last_update_ns = time.time_ns()
            except json.JSONDecodeError:
                items = [x.strip() for x in hot_raw.split(",") if x.strip()]
                if items:
                    self.hot_prefixes = set(items)
                    self.seen_headers += 1
                    self.last_update_ns = time.time_ns()
        if advice_raw:
            self.update(advice_raw)


# Common single-token English words in Qwen3/GPT BPE so synthetic fillers match
# target token budgets at ~1.00x (instead of multi-token markers like "p4095").
_SINGLE_TOKEN_VOCAB: tuple[str, ...] = (
    "the", "and", "for", "with", "that", "from", "this", "have",
    "code", "file", "line", "test", "data", "work", "time", "name",
    "path", "type", "list", "true", "none", "else", "load", "save",
    "read", "edit", "call", "pass", "fail", "exit", "step", "task",
    "user", "tool", "find", "make", "run", "get", "set", "add",
    "new", "old", "end", "log", "out", "key", "map", "job",
    "fix", "bug", "lib", "var", "str", "int", "check", "state",
    "value", "build", "error", "input", "class", "model", "query", "cache",
)


def _deterministic_words(seed_key: str, count: int) -> str:
    """Emit `count` space-separated single-token words deterministically per seed_key."""
    if count <= 0:
        return ""
    digest = int.from_bytes(hashlib.blake2b(seed_key.encode("utf-8"), digest_size=8).digest(), "big")
    rng = random.Random(digest)
    vocab = list(_SINGLE_TOKEN_VOCAB)
    rng.shuffle(vocab)
    n = len(vocab)
    # Use small deterministic step permutation so repeating cycles stay unique per seed_key.
    return " ".join(vocab[(i * 13 + (i // n) * 7) % n] for i in range(count))


def make_prompt_text(group_id: str, traj_id: str, shared_prefix_tokens: int, delta_tokens: int, turn_idx: int) -> str:
    """Deterministic prefix-preserving prompt text sized ~1.00x to Qwen3 token budgets.

    All G rollouts in the same prompt group share an identical byte-for-byte prefix
    keyed only on `group_id`, while distinct groups and trajectories stay distinct.
    """
    if turn_idx == 0:
        shared = _deterministic_words(f"grp:{group_id}", max(1, shared_prefix_tokens))
        unique = _deterministic_words(f"traj:{traj_id}:t0", max(1, delta_tokens))
        return shared + " " + unique
    return _deterministic_words(f"traj:{traj_id}:t{turn_idx}", max(1, delta_tokens))


def make_assistant_filler(traj_id: str, turn_idx: int, out_tokens: int) -> str:
    return _deterministic_words(f"asst:{traj_id}:t{turn_idx}", max(1, out_tokens))


def build_group_plan(
    pool_path: Path,
    steps: int,
    groups_per_step: int,
    rollouts_per_group: int,
    seed: int,
) -> list[list[dict[str, Any]]]:
    groups = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not groups:
        raise ValueError(f"RL pool is empty: {pool_path}")
    rng = random.Random(seed)
    plan: list[list[dict[str, Any]]] = []
    for _step_idx in range(steps):
        order = list(groups)
        rng.shuffle(order)
        if len(order) < groups_per_step:
            # Repeat deterministically with distinct step prefix if pool smaller than P*steps.
            while len(order) < groups_per_step:
                order.extend(groups)
        chosen = []
        for g in order[:groups_per_step]:
            trajs = list(g["trajectories"][:rollouts_per_group])
            chosen.append(dict(g, trajectories=trajs))
        plan.append(chosen)
    return plan


async def post_lifecycle_event(
    session: Any,
    router_url: str | None,
    auth_header: str | None,
    payload: dict[str, Any],
    lifecycle_fp: Any,
) -> None:
    event = {"unix_ns": time.time_ns(), **payload}
    if router_url and auth_header:
        try:
            # Matches Router contract: /v1/kv/session/events expects Authorization;
            # /v1/chat/completions uses x-kv-control-authorization.
            async with session.post(
                router_url.rstrip("/") + "/v1/kv/session/events",
                json=payload,
                headers={"Authorization": auth_header},
            ) as resp:
                event["router_status"] = resp.status
        except Exception as exc:  # noqa: BLE001 - lifecycle hints must never abort replay
            event["router_error"] = str(exc)
    lifecycle_fp.write(json.dumps(event, separators=(",", ":")) + "\n")


async def run_step(
    step_idx: int,
    groups: list[dict[str, Any]],
    args: argparse.Namespace,
    session: Any | None,
    auth_header: str | None,
    req_fp: Any,
    lifecycle_fp: Any,
) -> dict[str, Any]:
    step_start_ns = time.time_ns()
    feedback = FeedbackState()
    sem = asyncio.Semaphore(args.max_concurrency)
    pending_groups = list(groups)
    active_group_tasks: set[asyncio.Task[None]] = set()
    active_group_est_tokens: dict[asyncio.Task[None], int] = {}
    active_trajs = 0
    group_active_trajs: dict[str, int] = {}
    total_trajs = sum(len(g["trajectories"]) for g in groups)
    completed_trajs = 0
    early_stop_count = 0
    suppress_l3_emitted = False
    suppress_l3_remaining_trajs: int | None = None
    traj_durations_s: list[float] = []
    request_count = 0
    prompt_tokens_total = 0
    output_tokens_total = 0
    errors = 0
    hot_dispatches = 0
    cold_throttles = 0
    proactive_active_throttles = 0
    cold_stagger_waits = 0
    effective_policy = "static_l2" if args.feedback_l2_admission_gating else args.feedback_admission_policy
    stagger_s = (0.0 if args.dry_run else 20.0) if args.feedback_cold_stagger_s is None else max(0.0, float(args.feedback_cold_stagger_s))
    last_cold_admit_mono: float | None = None
    l2_budget_tokens = args.cluster_l2_tokens
    l2_safe_tokens = int(l2_budget_tokens * args.l2_high_water)
    est_traj_tokens: dict[str, tuple[str, int, int]] = {}

    def register_group_trajs(grp: dict[str, Any]) -> None:
        """Synchronously reserve each admitted trajectory's estimated KV footprint.

        Prevents tick-0 multi-group floods while allowing every finished/early-stop
        trajectory to free its headroom immediately in `finally:`.
        """
        rkey = f"step{step_idx}-{grp['group_id']}"
        sp = int(grp.get("shared_prefix_tokens", 0))
        tail = max(4096, args.avg_active_tokens_estimate - sp)
        for tr in grp["trajectories"]:
            sid = f"step{step_idx}-{tr['traj_id']}"
            est_traj_tokens.setdefault(sid, (rkey, sp, tail))

    def remaining_active_tokens() -> int:
        # Count each active group's shared prefix once plus each active trajectory's unique tail.
        if not est_traj_tokens:
            return active_trajs * args.avg_active_tokens_estimate
        total = 0
        seen_groups: set[str] = set()
        for gkey, sp, tail in est_traj_tokens.values():
            if gkey not in seen_groups:
                seen_groups.add(gkey)
                total += sp
            total += tail
        return total

    def est_group_tokens(grp: dict[str, Any]) -> int:
        # Dispatch-time visible estimate: shared prefix counted once + G * unique tail estimate.
        sp = int(grp.get("shared_prefix_tokens", 0))
        per_traj_tail = max(4096, args.avg_active_tokens_estimate - sp)
        return sp + len(grp["trajectories"]) * per_traj_tail

    def pop_next_group() -> dict[str, Any] | None:
        nonlocal hot_dispatches, cold_throttles, proactive_active_throttles, cold_stagger_waits, last_cold_admit_mono
        if not pending_groups:
            return None
        if args.mode == "passive":
            return pending_groups.pop(0)
        # Bidirectional feedback mode: prefer groups whose shared prefix is hot in L2.
        for idx, grp in enumerate(pending_groups):
            key = f"step{step_idx}-{grp['group_id']}"
            if key in feedback.hot_prefixes or grp["group_id"] in feedback.hot_prefixes:
                hot_dispatches += 1
                return pending_groups.pop(idx)
        # Always allow the first active group to make progress.
        if not active_group_tasks:
            last_cold_admit_mono = time.monotonic()
            return pending_groups.pop(0)
        # Gate cold group admission on live Router feedback (normal dispatch + L2/L3 headroom).
        pressured = not should_admit_cold_group(feedback, args.l2_high_water, args.feedback_l3_admit_threshold)
        next_grp = pending_groups[0]
        over_proactive_budget = False
        if effective_policy == "hybrid":
            # Proactive active-trajectory working-set cap: prevents cold-start floods
            # while freeing headroom the instant individual early-stop/short trajectories finish.
            if (remaining_active_tokens() + est_group_tokens(next_grp)) > l2_budget_tokens:
                over_proactive_budget = True
                proactive_active_throttles += 1
        elif effective_policy == "static_l2":
            # Legacy static group-level cap against l2_safe_tokens (matches v1_gated ablation).
            effective_active = max(remaining_active_tokens(), sum(active_group_est_tokens.values()))
            if (effective_active + est_group_tokens(next_grp)) > l2_safe_tokens:
                over_proactive_budget = True
        if pressured or over_proactive_budget:
            cold_throttles += 1
            return None
        # Pace consecutive cold-group launches so live Router telemetry reflects each wave
        # before admitting the next group.
        now_mono = time.monotonic()
        if stagger_s > 0.0 and last_cold_admit_mono is not None and (now_mono - last_cold_admit_mono) < stagger_s:
            cold_stagger_waits += 1
            return None
        last_cold_admit_mono = now_mono
        return pending_groups.pop(0)

    async def run_trajectory(grp: dict[str, Any], traj: dict[str, Any]) -> None:
        nonlocal active_trajs, completed_trajs, early_stop_count, suppress_l3_emitted, suppress_l3_remaining_trajs
        nonlocal request_count, prompt_tokens_total, output_tokens_total, errors
        active_trajs += 1
        t0 = time.monotonic()
        routing_key = f"step{step_idx}-{grp['group_id']}"
        group_active_trajs[routing_key] = group_active_trajs.get(routing_key, 0) + 1
        session_id = f"step{step_idx}-{traj['traj_id']}"
        shared_p = int(grp.get("shared_prefix_tokens", 0))
        est_traj_tokens.setdefault(session_id, (routing_key, shared_p, max(4096, args.avg_active_tokens_estimate - shared_p)))
        history_parts: list[str] = []
        cum_prompt = 0
        try:
            for turn in traj["turns"]:
                turn_idx = int(turn["turn_idx"])
                delta_in = int(turn["new_input_tokens"])
                out_tok = int(turn["output_tokens"])
                tool_kind = str(turn.get("tool_kind", "other"))
                wait_s = float(turn.get("tool_wait_s", 0.0)) * args.wait_scale
                sim_wait = min(wait_s, 0.005) if args.dry_run else wait_s

                if turn_idx == 0:
                    history_parts.append(make_prompt_text(routing_key, traj["traj_id"], int(grp["shared_prefix_tokens"]), delta_in, 0))
                    cum_prompt = int(grp["shared_prefix_tokens"]) + delta_in
                else:
                    history_parts.append(make_prompt_text(routing_key, traj["traj_id"], 0, delta_in, turn_idx))
                    cum_prompt += delta_in
                est_traj_tokens[session_id] = (
                    routing_key,
                    shared_p,
                    max(est_traj_tokens[session_id][2], max(0, cum_prompt - shared_p)),
                )

                req_id = f"{session_id}-t{turn_idx}"
                kv_context = {
                    "session_id": session_id,
                    "incarnation": f"rl-step-{step_idx}",
                    "branch_id": "main",
                    "group_id": routing_key,
                    "revision": (turn_idx + 1) * 8,
                    "branch_revision": (turn_idx + 1) * 8,
                    "request_id": req_id,
                    "request_incarnation": "once",
                    "rl_step": step_idx,
                    "group_size": len(grp["trajectories"]),
                    "tool_name": tool_kind,
                    "remaining_group_trajectories": group_active_trajs.get(routing_key, 0),
                    "weight_update_imminent": bool(suppress_l3_emitted),
                }
                if args.oracle_timing:
                    kv_context["oracle_tool_wait_s"] = round(wait_s, 4)
                    kv_context["oracle_is_final_turn"] = (turn_idx == len(traj["turns"]) - 1)

                req_start_ns = time.time_ns()
                ttft_ms = 0.0
                e2e_ms = 0.0
                itl_samples_ms: list[float] = []
                reported_prompt_tokens = cum_prompt
                err_msg = None

                async with sem:
                    if args.dry_run:
                        await asyncio.sleep(0.001)
                        ttft_ms = 10.0 + 0.0005 * cum_prompt
                        e2e_ms = ttft_ms + 2.0 * out_tok * 0.01
                        if out_tok > 1:
                            itl_samples_ms = [round((e2e_ms - ttft_ms) / max(1, out_tok - 1), 3)]
                        if args.mode == "feedback":
                            fake = {
                                "hot_prefixes": [routing_key],
                                "l2_utilization": min(0.95, remaining_active_tokens() / max(1, l2_budget_tokens)),
                                "l3_congestion": "low",
                                "recommended_dispatch": "normal",
                            }
                            feedback.update(json.dumps(fake))
                    else:
                        payload = {
                            "model": args.model,
                            "messages": [{"role": "user", "content": "".join(history_parts)}],
                            "max_tokens": out_tok,
                            "temperature": 0.0,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                            "ignore_eos": True,
                            "kv_context": kv_context,
                        }
                        # /v1/chat/completions expects x-kv-control-authorization.
                        headers = {ROUTING_KEY_HEADER: routing_key}
                        if auth_header:
                            headers[AUTH_HEADER] = auth_header
                        first_tok_ns = None
                        prev_tok_ns = None
                        try:
                            async with session.post(
                                args.router_url.rstrip("/") + "/v1/chat/completions",
                                json=payload,
                                headers=headers,
                            ) as resp:
                                feedback.update_from_headers(resp.headers)
                                if resp.status != 200:
                                    err_msg = f"HTTP {resp.status}"
                                    errors += 1
                                else:
                                    async for raw_line in resp.content:
                                        now_ns = time.time_ns()
                                        if b"usage" in raw_line and b"prompt_tokens" in raw_line:
                                            stripped = raw_line.strip()
                                            if stripped.startswith(b"data: "):
                                                try:
                                                    chunk = json.loads(stripped[6:])
                                                    pt = (chunk.get("usage") or {}).get("prompt_tokens")
                                                    if isinstance(pt, int) and pt > 0:
                                                        reported_prompt_tokens = pt
                                                except json.JSONDecodeError:
                                                    pass
                                        if b"delta" in raw_line:
                                            if first_tok_ns is None:
                                                first_tok_ns = now_ns
                                            elif prev_tok_ns is not None:
                                                itl_samples_ms.append(round((now_ns - prev_tok_ns) / 1e6, 3))
                                            prev_tok_ns = now_ns
                        except Exception as exc:  # noqa: BLE001
                            err_msg = str(exc)
                            errors += 1
                        req_end_ns = time.time_ns()
                        e2e_ms = (req_end_ns - req_start_ns) / 1e6
                        ttft_ms = ((first_tok_ns or req_end_ns) - req_start_ns) / 1e6
                        tpot_ms = max(0.0, (e2e_ms - ttft_ms) / max(out_tok - 1, 1)) if out_tok > 1 else None
                        request_count += 1
                        prompt_tokens_total += reported_prompt_tokens
                        output_tokens_total += out_tok
                        req_fp.write(json.dumps({
                            "step": step_idx,
                            "group_id": routing_key,
                            "traj_id": session_id,
                            "request_id": req_id,
                            "turn_idx": turn_idx,
                            "tool_kind": tool_kind,
                            "tool_wait_s": round(wait_s, 4),
                            "prompt_tokens": reported_prompt_tokens,
                            "completion_tokens": out_tok,
                            "request_start_ns": req_start_ns,
                            "request_end_ns": req_end_ns,
                            "ttft_ms": round(ttft_ms, 3),
                            "e2e_ms": round(e2e_ms, 3),
                            "tpot_ms": round(tpot_ms, 3) if tpot_ms is not None else None,
                            "itl_samples_ms": itl_samples_ms,
                            "early_stop_traj": bool(traj.get("early_stop")),
                            "error": err_msg,
                        }, separators=(",", ":")) + "\n")
                        history_parts.append(" " + make_assistant_filler(traj["traj_id"], turn_idx, out_tok))
                        cum_prompt += out_tok
                        if turn_idx < len(traj["turns"]) - 1 and sim_wait > 0:
                            await asyncio.sleep(sim_wait)
                        continue

                req_end_ns = time.time_ns()
                tpot_ms = max(0.0, (e2e_ms - ttft_ms) / max(out_tok - 1, 1)) if out_tok > 1 else None
                request_count += 1
                prompt_tokens_total += reported_prompt_tokens
                output_tokens_total += out_tok
                req_fp.write(json.dumps({
                    "step": step_idx,
                    "group_id": routing_key,
                    "traj_id": session_id,
                    "request_id": req_id,
                    "turn_idx": turn_idx,
                    "tool_kind": tool_kind,
                    "tool_wait_s": round(wait_s, 4),
                    "prompt_tokens": reported_prompt_tokens,
                    "completion_tokens": out_tok,
                    "request_start_ns": req_start_ns,
                    "request_end_ns": req_end_ns,
                    "ttft_ms": round(ttft_ms, 3),
                    "e2e_ms": round(e2e_ms, 3),
                    "tpot_ms": round(tpot_ms, 3) if tpot_ms is not None else None,
                    "itl_samples_ms": itl_samples_ms,
                    "early_stop_traj": bool(traj.get("early_stop")),
                    "error": err_msg,
                }, separators=(",", ":")) + "\n")
                history_parts.append(" " + make_assistant_filler(traj["traj_id"], turn_idx, out_tok))
                cum_prompt += out_tok
                if turn_idx < len(traj["turns"]) - 1 and sim_wait > 0:
                    await asyncio.sleep(sim_wait)

            if traj.get("early_stop"):
                early_stop_count += 1
            if args.emit_lifecycle_events:
                await post_lifecycle_event(session, args.router_url if not args.dry_run else None, auth_header, {
                    "event": "session_finished",
                    "session_id": session_id,
                    "group_id": routing_key,
                    "rl_step": step_idx,
                    "early_stop": bool(traj.get("early_stop")),
                    "reason": "early_stop" if traj.get("early_stop") else "finished",
                }, lifecycle_fp)
        finally:
            active_trajs -= 1
            est_traj_tokens.pop(session_id, None)
            group_active_trajs[routing_key] = max(0, group_active_trajs.get(routing_key, 1) - 1)
            completed_trajs += 1
            traj_durations_s.append(time.monotonic() - t0)
            if (
                args.mode == "feedback"
                and not suppress_l3_emitted
                and not pending_groups
                and args.emit_lifecycle_events
                and remaining_active_tokens() <= l2_safe_tokens
            ):
                suppress_l3_emitted = True
                suppress_l3_remaining_trajs = active_trajs
                await post_lifecycle_event(session, args.router_url if not args.dry_run else None, auth_header, {
                    "event": "suppress_l3_write",
                    "rl_step": step_idx,
                    "remaining_active_trajs": active_trajs,
                    "estimated_active_tokens": remaining_active_tokens(),
                    "l2_safe_tokens": l2_safe_tokens,
                }, lifecycle_fp)

    async def run_group(grp: dict[str, Any]) -> None:
        await asyncio.gather(*(run_trajectory(grp, tr) for tr in grp["trajectories"]))

    # Dispatch loop: admit groups up to max_active_groups while respecting feedback.
    while pending_groups or active_group_tasks:
        while len(active_group_tasks) < args.max_active_groups:
            nxt = pop_next_group()
            if nxt is None:
                break
            register_group_trajs(nxt)
            task = asyncio.create_task(run_group(nxt))
            active_group_tasks.add(task)
            active_group_est_tokens[task] = est_group_tokens(nxt)
        if not active_group_tasks:
            break
        done, active_group_tasks = await asyncio.wait(
            active_group_tasks,
            timeout=0.5,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            active_group_est_tokens.pop(task, None)
            task.result()

    # Explicit weight_update boundary between RL steps.
    if args.emit_lifecycle_events:
        await post_lifecycle_event(session, args.router_url if not args.dry_run else None, auth_header, {
            "event": "weight_update",
            "rl_step": step_idx,
            "invalidate_all": True,
        }, lifecycle_fp)

    step_end_ns = time.time_ns()
    traj_durations_s.sort()
    median_traj = traj_durations_s[len(traj_durations_s) // 2] if traj_durations_s else 0.0
    max_traj = traj_durations_s[-1] if traj_durations_s else 0.0
    return {
        "step_idx": step_idx,
        "start_unix_ns": step_start_ns,
        "end_unix_ns": step_end_ns,
        "step_time_s": round((step_end_ns - step_start_ns) / 1e9, 4),
        "groups": len(groups),
        "trajectories_total": total_trajs,
        "trajectories_completed": completed_trajs,
        "early_stop_count": early_stop_count,
        "requests": request_count,
        "errors": errors,
        "prompt_tokens_total": prompt_tokens_total,
        "output_tokens_total": output_tokens_total,
        "median_traj_s": round(median_traj, 4),
        "max_traj_s": round(max_traj, 4),
        "tail_straggler_ratio": round(max_traj / median_traj, 3) if median_traj > 0 else None,
        "feedback_headers_seen": feedback.seen_headers,
        "hot_group_dispatches": hot_dispatches,
        "cold_group_throttles": cold_throttles,
        "proactive_active_throttles": proactive_active_throttles,
        "cold_stagger_waits": cold_stagger_waits,
        "feedback_admission_policy": effective_policy,
        "feedback_active_traj_gating": (effective_policy == "hybrid"),
        "feedback_cold_stagger_s": stagger_s,
        "feedback_l3_admit_threshold": args.feedback_l3_admit_threshold,
        "feedback_l2_admission_gating": (effective_policy == "static_l2"),
        "suppress_l3_emitted": suppress_l3_emitted,
        "suppress_l3_remaining_trajs": suppress_l3_remaining_trajs,
        "cluster_l2_tokens": l2_budget_tokens,
        "l2_safe_tokens": l2_safe_tokens,
    }


async def run_all(args: argparse.Namespace) -> None:
    if args.dram_gib_total is not None and args.dram_gib_total > 0:
        args.cluster_l2_tokens = int((args.dram_gib_total * (1 << 30)) // args.bytes_per_token)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = build_group_plan(args.pool, args.steps, args.groups_per_step, args.rollouts_per_group, args.seed)
    auth_header = None
    if args.control_config and args.control_config.is_file():
        cfg = json.loads(args.control_config.read_text(encoding="utf-8"))
        token = cfg.get("control_bearer")
        if token:
            auth_header = f"Bearer {token}"

    manifest = {
        "schema_version": 1,
        "mode": args.mode,
        "oracle_timing": args.oracle_timing,
        "dry_run": args.dry_run,
        "pool_path": str(args.pool),
        "pool_sha256": sha256_file(args.pool),
        "model": args.model,
        "router_url": args.router_url,
        "steps": args.steps,
        "groups_per_step": args.groups_per_step,
        "rollouts_per_group": args.rollouts_per_group,
        "max_active_groups": args.max_active_groups,
        "max_concurrency": args.max_concurrency,
        "wait_scale": args.wait_scale,
        "l2_high_water": args.l2_high_water,
        "l3_high_water": args.l3_high_water,
        "feedback_admission_policy": "static_l2" if args.feedback_l2_admission_gating else args.feedback_admission_policy,
        "feedback_active_traj_gating": (not args.feedback_l2_admission_gating and args.feedback_admission_policy == "hybrid"),
        "feedback_l3_admit_threshold": args.feedback_l3_admit_threshold,
        "feedback_cold_stagger_s": (0.0 if args.dry_run else 20.0) if args.feedback_cold_stagger_s is None else max(0.0, float(args.feedback_cold_stagger_s)),
        "feedback_l2_admission_gating": bool(args.feedback_l2_admission_gating),
        "cluster_l2_tokens": args.cluster_l2_tokens,
        "seed": args.seed,
        "git_commit": git_commit(),
        "started_unix_ns": time.time_ns(),
    }
    (args.out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    session = None
    if not args.dry_run:
        import aiohttp
        session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=args.request_timeout_s),
            connector=aiohttp.TCPConnector(limit=max(64, args.max_concurrency * 2)),
        )

    try:
        with (
            (args.out / "rl_requests.jsonl").open("w", encoding="utf-8") as req_fp,
            (args.out / "rl_steps.jsonl").open("w", encoding="utf-8") as step_fp,
            (args.out / "lifecycle.jsonl").open("w", encoding="utf-8") as lifecycle_fp,
        ):
            for step_idx, groups in enumerate(plan):
                summary = await run_step(step_idx, groups, args, session, auth_header, req_fp, lifecycle_fp)
                step_fp.write(json.dumps(summary, separators=(",", ":")) + "\n")
                step_fp.flush()
                print(json.dumps(summary), flush=True)
    finally:
        if session is not None:
            await session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True, help="Prepared rl_pool.jsonl path")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--router-url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="qwen3-agentx")
    parser.add_argument("--mode", choices=("passive", "feedback"), default="passive")
    parser.add_argument(
        "--ideal-timing", "--oracle-timing", dest="oracle_timing", action="store_true",
        help="Include ground-truth tool_wait_s in kv_context (ideal timing reference ablation only)",
    )
    parser.add_argument("--emit-lifecycle-events", action="store_true", help="Send session_finished / suppress_l3_write / weight_update events")
    parser.add_argument("--control-config", type=Path, help="Optional JSON file containing control_bearer")
    parser.add_argument("--steps", type=int, default=2, help="Number of RL rollout steps")
    parser.add_argument("--groups-per-step", type=int, default=8, help="P prompt groups per step")
    parser.add_argument("--rollouts-per-group", type=int, default=4, help="G parallel trajectories per prompt group")
    parser.add_argument("--max-active-groups", type=int, default=8)
    parser.add_argument("--max-concurrency", type=int, default=32)
    parser.add_argument("--wait-scale", type=float, default=1.0, help="Multiplier on tool wait durations")
    parser.add_argument("--l2-high-water", type=float, default=0.80)
    parser.add_argument("--l3-high-water", type=float, default=0.75)
    parser.add_argument("--feedback-l3-admit-threshold", type=float, default=0.50, help="In feedback mode, require live l3_congestion < threshold to admit a new cold group")
    parser.add_argument("--feedback-cold-stagger-s", type=float, default=None, help="Minimum stagger seconds between admitting consecutive cold groups in feedback mode (default: 20.0 live, 0.0 dry-run)")
    parser.add_argument("--dram-gib-total", type=float, default=None, help="Cluster Mooncake DRAM GiB; computes cluster_l2_tokens = dram_gib_total*GiB/bytes_per_token")
    parser.add_argument("--bytes-per-token", type=int, default=262144, help="KV cache bytes/token (262144 for Qwen3-32B BF16)")
    parser.add_argument("--cluster-l2-tokens", type=int, default=262144, help="Default matches 64 GiB Qwen3-32B cluster DRAM")
    parser.add_argument(
        "--feedback-admission-policy", choices=("hybrid", "reactive", "static_l2"), default="hybrid",
        help="Cold-group admission policy in feedback mode: hybrid (proactive active-traj budget + live Router feedback + stagger, default), reactive (live feedback + stagger only), or static_l2 (legacy group-level l2_safe_tokens cap)",
    )
    parser.add_argument("--feedback-l2-admission-gating", action=argparse.BooleanOptionalAction, default=False, help="Legacy alias selecting static_l2 peak-sum token-cap admission gate")
    parser.add_argument("--avg-active-tokens-estimate", type=int, default=32768)
    parser.add_argument("--request-timeout-s", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--dry-run", action="store_true", help="Run CPU simulation without HTTP server")
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
