#!/usr/bin/env python3
"""Compare two completed TokenOrchestrator benchmark runs for consistency & deltas.

Checks:
  1. Matched request token counts (prompt_tokens, completion_tokens) across paired
     request IDs to verify output consistency between baseline and candidate.
  2. Fairness parity check (`eviction_policy`, `bucket_discard` presence/failures,
     and `block_device` bypass warnings).
  3. Side-by-side deltas for throughput, TTFT/E2E/ITL (mean/p50/p95/p99), Linker SSD
     stall time, DRAM utilization/eviction, process IO vs block-device read/write bytes,
     and RL step time (when present).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from parse_metrics import parse_run


def pct_delta(before: float | None, after: float | None) -> float | None:
    if before is None or after is None or before <= 0:
        return None
    return round((after / before - 1.0) * 100.0, 2)


def index_requests(run_dir: Path) -> dict[str, tuple[int | None, int | None]]:
    index: dict[str, tuple[int | None, int | None]] = {}
    aiperf = run_dir / "agentx" / "profile_export.jsonl"
    rl = run_dir / "rl_requests.jsonl"
    if aiperf.is_file():
        with aiperf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                meta = row.get("metadata", {})
                if meta.get("phase_kind") not in (None, "profiling"):
                    continue
                if row.get("error") or meta.get("was_cancelled") or meta.get("context_overflow_skip"):
                    continue
                trace_id = meta.get("source_trace_id")
                if trace_id is not None:
                    outer = meta.get("source_outer_idx")
                    inner = meta.get("source_inner_idx")
                    rid = f"{trace_id}:{outer}:{inner}"
                else:
                    rid = meta.get("x_request_id")
                if not rid:
                    continue
                metrics = row.get("metrics", {})
                pt = (metrics.get("usage_prompt_tokens") or {}).get("value")
                ct = (metrics.get("usage_completion_tokens") or {}).get("value")
                index[str(rid)] = (int(pt) if pt is not None else None, int(ct) if ct is not None else None)
    elif rl.is_file():
        with rl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("error"):
                    continue
                rid = row.get("request_id")
                if not rid:
                    continue
                pt = row.get("prompt_tokens")
                ct = row.get("completion_tokens")
                index[str(rid)] = (int(pt) if pt is not None else None, int(ct) if ct is not None else None)
    return index


def compare(baseline_dir: Path, candidate_dir: Path, duration: float | None, stabilize: float) -> dict[str, Any]:
    base_report = parse_run(baseline_dir, duration, stabilize)
    cand_report = parse_run(candidate_dir, duration, stabilize)

    base_idx = index_requests(baseline_dir)
    cand_idx = index_requests(candidate_dir)
    common = base_idx.keys() & cand_idx.keys()
    prompt_mismatch = sum(
        1 for k in common
        if base_idx[k][0] is not None and cand_idx[k][0] is not None and base_idx[k][0] != cand_idx[k][0]
    )
    output_mismatch = sum(
        1 for k in common
        if base_idx[k][1] is not None and cand_idx[k][1] is not None and base_idx[k][1] != cand_idx[k][1]
    )

    bf = base_report["fairness_audit"]
    cf = cand_report["fairness_audit"]
    mismatches: list[str] = []
    if bf.get("eviction_policy") != cf.get("eviction_policy"):
        mismatches.append(f"eviction_policy differs: {bf.get('eviction_policy')} vs {cf.get('eviction_policy')}")
    if (bf["bucket_discard"]["entries"] > 0) != (cf["bucket_discard"]["entries"] > 0):
        mismatches.append("bucket_discard proof presence differs between runs")
    if bf["bucket_discard"]["failures"] > 0 or cf["bucket_discard"]["failures"] > 0:
        mismatches.append(
            f"bucket_discard failures: base={bf['bucket_discard']['failures']} cand={cf['bucket_discard']['failures']}"
        )

    bp, cp = base_report["performance"], cand_report["performance"]
    bs, cs = base_report["storage_and_engine"], cand_report["storage_and_engine"]

    deltas: dict[str, float | None] = {
        "requests_per_s_pct": pct_delta(bp["requests_per_s"], cp["requests_per_s"]),
        "prompt_tokens_per_s_pct": pct_delta(bp.get("prompt_tokens_per_s"), cp.get("prompt_tokens_per_s")),
        "output_tokens_per_s_pct": pct_delta(bp["output_tokens_per_s"], cp["output_tokens_per_s"]),
        "total_tokens_per_s_pct": pct_delta(bp.get("total_tokens_per_s"), cp.get("total_tokens_per_s")),
        "linker_ssd_stall_s_pct": pct_delta(bs.get("linker_ssd_stall_s"), cs.get("linker_ssd_stall_s")),
        "block_device_read_bytes_pct": pct_delta(bs.get("block_device_read_bytes"), cs.get("block_device_read_bytes")),
        "block_device_write_bytes_pct": pct_delta(bs.get("block_device_write_bytes"), cs.get("block_device_write_bytes")),
        "dram_evicted_tokens_pct": pct_delta(bs.get("dram_evicted_tokens"), cs.get("dram_evicted_tokens")),
    }
    for metric in ("ttft_ms", "e2e_ms", "tpot_ms", "itl_ms"):
        bm = bp.get(metric) or {}
        cm = cp.get(metric) or {}
        for stat in ("mean", "p50", "p95", "p99"):
            deltas[f"{metric}_{stat}_pct"] = pct_delta(bm.get(stat), cm.get(stat))
    brl = bp.get("rl_rollout") or {}
    crl = cp.get("rl_rollout") or {}
    if brl and crl:
        deltas["rl_step_time_mean_s_pct"] = pct_delta(
            (brl.get("step_time_s") or {}).get("mean"),
            (crl.get("step_time_s") or {}).get("mean"),
        )

    return {
        "schema_version": 1,
        "baseline_dir": str(baseline_dir),
        "candidate_dir": str(candidate_dir),
        "consistency": {
            "baseline_requests": len(base_idx),
            "candidate_requests": len(cand_idx),
            "matched_requests": len(common),
            "prompt_token_mismatches": prompt_mismatch,
            "completion_token_mismatches": output_mismatch,
        },
        "fairness_check": {
            "fair": len(mismatches) == 0,
            "mismatches": mismatches,
            "baseline_warnings": bf.get("warnings", []),
            "candidate_warnings": cf.get("warnings", []),
        },
        "delta_percent": deltas,
        "baseline": base_report,
        "candidate": cand_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("candidate_dir", type=Path)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--stabilize", type=float, default=0.0)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    result = compare(args.baseline_dir, args.candidate_dir, args.duration, args.stabilize)
    text = json.dumps(result, indent=2) + "\n"
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
