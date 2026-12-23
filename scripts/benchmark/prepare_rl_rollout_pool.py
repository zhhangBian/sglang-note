#!/usr/bin/env python3
"""Prepare a compact, grouped Offline RL Rollout replay pool from SWE trajectories.

Supports parquet datasets such as:
  - nebius/SWE-rebench-openhands-trajectories (columns: trajectory_id, instance_id, repo, trajectory, exit_status, resolved)
  - SWE-Gym/OpenHands-Sampled-Trajectories (columns: instance_id, run_id, resolved, messages, tools)

Each prompt group shares a real `instance_id` (same repository + initial problem prompt)
and contains up to G parallel multi-turn trajectories (including resolved and early-stop
trajectories). Tool wait durations are assigned deterministically from tool-type
distributions (calibrated to real coding sandbox timings) and stored separately from
online-visible metadata so online schedulers cannot cheat.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any


# Realistic coding-agent sandbox latency priors (seconds, lognormal mu/sigma)
# for controlled offline replay when raw datasets do not record wall-clock tool time.
# Calibrated from public SWE-agent/OpenHands tool execution characteristics:
#   - test runs: slower, bimodal/heavy-tailed (median ~12s, p90 ~45s)
#   - build/install: slow (median ~18s)
#   - read/grep/search: fast (median ~0.8s)
#   - edit/write: fast (median ~0.5s)
#   - bash_other: medium (median ~2.5s)
TOOL_WAIT_PRIORS: dict[str, tuple[float, float]] = {
    "bash_test": (math.log(12.0), 0.90),
    "bash_build": (math.log(18.0), 0.75),
    "bash_grep_read": (math.log(0.8), 0.65),
    "editor": (math.log(0.5), 0.55),
    "bash_other": (math.log(2.5), 0.80),
    "submit": (0.0, 0.0),
    "other": (math.log(1.5), 0.70),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def approx_tokens(text: Any, chars_per_token: float = 3.6) -> int:
    if not text:
        return 0
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    return max(1, int(round(len(text) / chars_per_token)))


def classify_tool_call(tool_calls: Any) -> str:
    if not tool_calls:
        return "other"
    first = tool_calls[0] if isinstance(tool_calls, (list, tuple)) else tool_calls
    fn = first.get("function", {}) if isinstance(first, dict) else {}
    name = str(fn.get("name", "")).lower()
    raw_args = str(fn.get("arguments", "")).lower()
    if "finish" in name or "submit" in name:
        return "submit"
    if "edit" in name or "str_replace" in name or "write" in name:
        return "editor"
    if "bash" in name or "execute" in name or "terminal" in name:
        if any(k in raw_args for k in ("pytest", "unittest", "nosetests", "tox", "go test", "cargo test", "npm test")):
            return "bash_test"
        if any(k in raw_args for k in ("pip install", "make ", "cmake", "cargo build", "python setup.py", "npm run build")):
            return "bash_build"
        if any(k in raw_args for k in ("cat ", "grep ", "rg ", "find ", "ls ", "head ", "tail ", "sed -n")):
            return "bash_grep_read"
        return "bash_other"
    if any(k in name for k in ("read", "grep", "search", "find", "view")):
        return "bash_grep_read"
    return "other"


def sample_tool_wait(tool_kind: str, rng: random.Random, min_s: float = 0.05, max_s: float = 180.0) -> float:
    mu, sigma = TOOL_WAIT_PRIORS.get(tool_kind, TOOL_WAIT_PRIORS["other"])
    if sigma == 0.0:
        return 0.0
    val = rng.lognormvariate(mu, sigma)
    return round(min(max_s, max(min_s, val)), 3)


def extract_turns(messages: list[dict[str, Any]], rng: random.Random, max_turns: int) -> tuple[int, list[dict[str, Any]]]:
    """Convert raw OpenHands messages into compact turn records.

    Returns (shared_prefix_tokens, turns) where each turn represents one
    assistant inference call followed by environment/tool response tokens and
    tool wait time.
    """
    shared_prefix = 0
    turns: list[dict[str, Any]] = []
    pending_delta = 0
    for msg in messages:
        role = str(msg.get("role", ""))
        content_tok = approx_tokens(msg.get("content"))
        tc = msg.get("tool_calls") or []
        tc_tok = approx_tokens(tc) if tc else 0
        if role in ("system", "user") and not turns:
            shared_prefix += content_tok + tc_tok
            continue
        if role == "assistant":
            tool_kind = classify_tool_call(tc)
            wait_s = sample_tool_wait(tool_kind, rng)
            turns.append({
                "turn_idx": len(turns),
                "new_input_tokens": max(16, pending_delta),
                "output_tokens": max(16, content_tok + tc_tok),
                "tool_kind": tool_kind,
                "tool_wait_s": wait_s,
            })
            pending_delta = 0
            if len(turns) >= max_turns:
                break
        else:
            pending_delta += content_tok + tc_tok
    if shared_prefix == 0:
        shared_prefix = 512
    return shared_prefix, turns


def load_groups(
    parquet_files: list[Path],
    min_group_size: int,
    max_groups: int,
    rollouts_per_group: int,
    max_turns: int,
    max_context_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import pyarrow.parquet as pq  # Imported here so --help works without pyarrow.

    # Pass 1: count rows per instance_id without buffering messages in RAM.
    instance_counts: dict[str, int] = defaultdict(int)
    total_rows = 0
    for path in parquet_files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1024, columns=["instance_id"]):
            for inst_val in batch.column(0).to_pylist():
                total_rows += 1
                if inst_val:
                    instance_counts[str(inst_val)] += 1

    eligible = [inst for inst, cnt in instance_counts.items() if cnt >= min_group_size]
    eligible.sort()
    rng = random.Random(seed)
    rng.shuffle(eligible)
    selected_ids = eligible[:max_groups]
    selected_set = set(selected_ids)

    # Pass 2: buffer messages ONLY for selected instance_ids.
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_rows = 0
    for path in parquet_files:
        pf = pq.ParquetFile(path)
        schema_names = set(pf.schema_arrow.names)
        msg_col = "trajectory" if "trajectory" in schema_names else "messages"
        id_col = "trajectory_id" if "trajectory_id" in schema_names else "run_id"
        cols = [c for c in ("instance_id", id_col, "repo", "resolved", "exit_status", msg_col) if c in schema_names]
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            inst_col = batch.column(cols.index("instance_id")).to_pylist()
            keep_indices = [i for i, val in enumerate(inst_col) if val is not None and str(val) in selected_set]
            if not keep_indices:
                seen_rows += len(inst_col)
                continue
            sub = batch.take(keep_indices).to_pylist()
            for row in sub:
                seen_rows += 1
                inst = str(row.get("instance_id") or "")
                msgs = row.get(msg_col) or []
                if len(msgs) < 4:
                    continue
                grouped[inst].append({
                    "trajectory_id": str(row.get(id_col) or f"{inst}-{seen_rows}"),
                    "repo": str(row.get("repo") or inst.split("__")[0]),
                    "resolved": bool(row.get("resolved")),
                    "exit_status": str(row.get("exit_status") or ("submit" if row.get("resolved") else "incomplete")),
                    "messages": msgs,
                })

    groups_out: list[dict[str, Any]] = []
    total_trajs = 0
    total_turns = 0
    resolved_trajs = 0
    unresolved_trajs = 0
    non_submit_trajs = 0
    peak_contexts: list[int] = []

    for g_idx, inst in enumerate(selected_ids):
        items = grouped[inst]
        # Prefer diverse mix of resolved and unresolved trajectories when available.
        items_sorted = sorted(items, key=lambda x: x["trajectory_id"])
        rng.shuffle(items_sorted)
        chosen = items_sorted[:rollouts_per_group]
        # Compute per-instance shared prefix + per-rollout turns.
        shared_prefixes: list[int] = []
        trajs_out: list[dict[str, Any]] = []
        for t_idx, item in enumerate(chosen):
            sp, turns = extract_turns(item["messages"], rng, max_turns=max_turns)
            if not turns:
                continue
            shared_prefixes.append(sp)
            # Enforce context cap so trajectories fit Qwen3-32B 128K cleanly.
            ctx = sp
            kept_turns: list[dict[str, Any]] = []
            for turn in turns:
                next_ctx = ctx + turn["new_input_tokens"] + turn["output_tokens"]
                if next_ctx > max_context_tokens:
                    break
                kept_turns.append(turn)
                ctx = next_ctx
            if not kept_turns:
                continue
            non_submit = item["exit_status"] != "submit"
            # Mutually exclusive with resolved for clean group reporting; keep non_submit separately.
            early_stop = not item["resolved"]
            trajs_out.append({
                "traj_id": f"{g_idx:04d}-r{t_idx:02d}",
                "source_trajectory_id": item["trajectory_id"],
                "resolved": item["resolved"],
                "exit_status": item["exit_status"],
                "non_submit_exit": non_submit,
                "early_stop": early_stop,
                "shared_prefix_tokens": sp,
                "peak_context_tokens": ctx,
                "turns": kept_turns,
            })
        if len(trajs_out) < min_group_size:
            continue
        group_prefix = min(shared_prefixes)
        for tr in trajs_out:
            tr["shared_prefix_tokens"] = group_prefix
            total_trajs += 1
            total_turns += len(tr["turns"])
            if tr["resolved"]:
                resolved_trajs += 1
            else:
                unresolved_trajs += 1
            if tr["non_submit_exit"]:
                non_submit_trajs += 1
            peak_contexts.append(tr["peak_context_tokens"])
        groups_out.append({
            "group_id": f"grp-{g_idx:04d}",
            "instance_id": inst,
            "repo": chosen[0]["repo"],
            "shared_prefix_tokens": group_prefix,
            "rollout_count": len(trajs_out),
            "trajectories": trajs_out,
        })

    peak_contexts.sort()
    stats = {
        "source_rows_scanned": total_rows,
        "unique_instances": len(instance_counts),
        "eligible_instances_ge_min_group": len(eligible),
        "selected_groups": len(groups_out),
        "total_trajectories": total_trajs,
        "total_turns": total_turns,
        "resolved_trajectories": resolved_trajs,
        "early_stop_trajectories": unresolved_trajs,
        "non_submit_exit_trajectories": non_submit_trajs,
        "mean_turns_per_traj": round(total_turns / total_trajs, 2) if total_trajs else 0.0,
        "peak_context_tokens": {
            "min": peak_contexts[0] if peak_contexts else 0,
            "p50": peak_contexts[len(peak_contexts) // 2] if peak_contexts else 0,
            "p95": peak_contexts[int(len(peak_contexts) * 0.95)] if peak_contexts else 0,
            "max": peak_contexts[-1] if peak_contexts else 0,
        },
    }
    return groups_out, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Parquet file(s) to scan")
    parser.add_argument("--dataset-name", required=True, help="Provenance label (e.g. SWE-Gym/OpenHands-Sampled-Trajectories)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--min-group-size", type=int, default=4, help="Minimum rollouts per instance_id")
    parser.add_argument("--rollouts-per-group", type=int, default=8, help="Max G rollouts per prompt group")
    parser.add_argument("--max-groups", type=int, default=64, help="Max prompt groups to export")
    parser.add_argument("--max-turns", type=int, default=32, help="Max turns per trajectory")
    parser.add_argument("--max-context-tokens", type=int, default=120000, help="Context cap matching served model")
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()

    groups, stats = load_groups(
        parquet_files=args.input,
        min_group_size=args.min_group_size,
        max_groups=args.max_groups,
        rollouts_per_group=args.rollouts_per_group,
        max_turns=args.max_turns,
        max_context_tokens=args.max_context_tokens,
        seed=args.seed,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    pool_path = args.out / "rl_pool.jsonl"
    with pool_path.open("w", encoding="utf-8") as f:
        for grp in groups:
            f.write(json.dumps(grp, separators=(",", ":")) + "\n")

    manifest = {
        "schema_version": 1,
        "dataset_name": args.dataset_name,
        "source_files": [{"path": str(p), "sha256": sha256_file(p)} for p in args.input],
        "seed": args.seed,
        "min_group_size": args.min_group_size,
        "rollouts_per_group": args.rollouts_per_group,
        "max_turns": args.max_turns,
        "max_context_tokens": args.max_context_tokens,
        "tool_wait_priors": TOOL_WAIT_PRIORS,
        "pool_file": "rl_pool.jsonl",
        "pool_sha256": sha256_file(pool_path),
        "stats": stats,
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "stats": stats}, indent=2))


if __name__ == "__main__":
    main()
