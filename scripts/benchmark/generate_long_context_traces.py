#!/usr/bin/env python3
"""Build deterministic 256K-512K long-context multi-turn Weka pools.

Filters real production traces (e.g., semianalysisai/cc-traces-weka-062126)
into development and holdout splits matching the PKU-IC AgentX pool layout:
  <out>/manifest.json
  <out>/development/{traces.jsonl, weka/0000.json, ...}
  <out>/holdout/{traces.jsonl, weka/0000.json, ...}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def summarize_traces(traces: list[dict[str, Any]]) -> dict[str, Any]:
    max_ins: list[int] = []
    req_ins: list[int] = []
    req_outs: list[int] = []
    total_reqs = 0
    subagent_reqs = 0
    for tr in traces:
        reqs = tr.get("requests", [])
        total_reqs += len(reqs)
        t_max = 0
        for r in reqs:
            inp = int(r.get("in", 0))
            out = int(r.get("out", 0))
            req_ins.append(inp)
            req_outs.append(out)
            if inp > t_max:
                t_max = inp
            if r.get("type") == "subagent":
                subagent_reqs += 1
        max_ins.append(t_max)
    max_ins.sort()
    req_ins.sort()
    req_outs.sort()
    return {
        "trace_count": len(traces),
        "total_requests": total_reqs,
        "subagent_requests": subagent_reqs,
        "trace_max_in_tokens": {
            "min": max_ins[0] if max_ins else 0,
            "p50": percentile(max_ins, 0.50),
            "p95": percentile(max_ins, 0.95),
            "max": max_ins[-1] if max_ins else 0,
        },
        "request_in_tokens": {
            "min": req_ins[0] if req_ins else 0,
            "p50": percentile(req_ins, 0.50),
            "p95": percentile(req_ins, 0.95),
            "max": req_ins[-1] if req_ins else 0,
        },
        "request_out_tokens": {
            "p50": percentile(req_outs, 0.50),
            "p95": percentile(req_outs, 0.95),
            "max": req_outs[-1] if req_outs else 0,
        },
    }


def write_split(out_dir: Path, split: str, traces: list[dict[str, Any]]) -> dict[str, Any]:
    split_dir = out_dir / split
    weka_dir = split_dir / "weka"
    weka_dir.mkdir(parents=True, exist_ok=True)
    traces_path = split_dir / "traces.jsonl"
    file_hashes: dict[str, str] = {}
    with traces_path.open("w", encoding="utf-8") as tf:
        for idx, tr in enumerate(traces):
            line = json.dumps(tr, separators=(",", ":"))
            tf.write(line + "\n")
            name = f"{idx:04d}.json"
            payload = (json.dumps(tr, indent=2) + "\n").encode("utf-8")
            (weka_dir / name).write_bytes(payload)
            file_hashes[name] = sha256_bytes(payload)
    return {
        "count": len(traces),
        "traces_jsonl_sha256": sha256_file(traces_path),
        "summary": summarize_traces(traces),
        "files": file_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Input Weka traces.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output pool directory")
    parser.add_argument("--min-tokens", type=int, default=262144, help="Min peak input tokens per trace")
    parser.add_argument("--max-tokens", type=int, default=524288, help="Max peak input tokens per trace")
    parser.add_argument("--margin-tokens", type=int, default=2048, help="Headroom below max-tokens for output")
    parser.add_argument("--max-requests-per-trace", type=int, default=0, help="Optional cap on requests/trace (0=unlimited)")
    parser.add_argument("--min-requests-per-trace", type=int, default=10, help="Minimum requests per trace")
    parser.add_argument("--dev-count", type=int, default=24, help="Number of traces in development split")
    parser.add_argument("--holdout-count", type=int, default=12, help="Number of traces in holdout split")
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--skip-source-sha256", action="store_true", help="Skip full source hash (tests only)")
    args = parser.parse_args()

    if args.min_tokens >= args.max_tokens:
        parser.error("--min-tokens must be < --max-tokens")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"Output directory is not empty: {args.out}")

    effective_max = args.max_tokens - args.margin_tokens
    candidates: list[dict[str, Any]] = []
    with args.source.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tr = json.loads(line)
            reqs = tr.get("requests", [])
            if len(reqs) < args.min_requests_per_trace:
                continue
            max_in = max((int(r.get("in", 0)) for r in reqs), default=0)
            if not (args.min_tokens <= max_in <= effective_max):
                continue
            # Ensure every request fits within max_tokens including its output length.
            if any(int(r.get("in", 0)) + int(r.get("out", 0)) > args.max_tokens for r in reqs):
                continue
            if args.max_requests_per_trace > 0 and len(reqs) > args.max_requests_per_trace:
                tr = dict(tr, requests=reqs[: args.max_requests_per_trace], truncated_to=args.max_requests_per_trace)
            candidates.append(tr)

    rng = random.Random(args.seed)
    candidates.sort(key=lambda t: str(t["id"]))
    rng.shuffle(candidates)

    total_needed = args.dev_count + args.holdout_count
    if len(candidates) < total_needed:
        raise RuntimeError(
            f"Only {len(candidates)} traces matched [{args.min_tokens}, {effective_max}], "
            f"need {total_needed} (dev={args.dev_count}, holdout={args.holdout_count})"
        )

    selected = candidates[:total_needed]
    dev_traces = selected[: args.dev_count]
    holdout_traces = selected[args.dev_count : total_needed]

    args.out.mkdir(parents=True, exist_ok=True)
    dev_info = write_split(args.out, "development", dev_traces)
    holdout_info = write_split(args.out, "holdout", holdout_traces)

    assignments = {str(t["id"]): "development" for t in dev_traces}
    assignments.update({str(t["id"]): "holdout" for t in holdout_traces})

    manifest = {
        "schema_version": 1,
        "dataset": "cc-traces-weka-long-context",
        "source_path": str(args.source),
        "source_sha256": None if args.skip_source_sha256 else sha256_file(args.source),
        "seed": args.seed,
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
        "margin_tokens": args.margin_tokens,
        "min_requests_per_trace": args.min_requests_per_trace,
        "max_requests_per_trace": args.max_requests_per_trace,
        "matched_candidates": len(candidates),
        "pools": {
            "development": dev_info["count"],
            "holdout": holdout_info["count"],
        },
        "sha256": {
            "development": dev_info["traces_jsonl_sha256"],
            "holdout": holdout_info["traces_jsonl_sha256"],
        },
        "summary": {
            "development": dev_info["summary"],
            "holdout": holdout_info["summary"],
        },
        "accepted": {
            "development": {str(t["id"]): {"file": f"{i:04d}.json", "sha256": dev_info["files"][f"{i:04d}.json"]} for i, t in enumerate(dev_traces)},
            "holdout": {str(t["id"]): {"file": f"{i:04d}.json", "sha256": holdout_info["files"][f"{i:04d}.json"]} for i, t in enumerate(holdout_traces)},
        },
        "assignments": assignments,
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(manifest_path),
        "matched_candidates": len(candidates),
        "development": dev_info["summary"],
        "holdout": holdout_info["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
