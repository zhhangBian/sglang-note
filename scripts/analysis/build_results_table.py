#!/usr/bin/env python3
"""Aggregate TokenOrchestrator parsed_metrics.json artifacts into Markdown, CSV, and SHA256SUMS.

Follows `research-area-standard/standard.md`:
  - Reports throughput, TTFT/E2E/ITL (mean/p50/p95/p99), Linker SSD stall,
    DRAM utilization & eviction, physical block-device read/write bytes & ratio,
    raw + net-inference SSD hit share, recompute ratio, worker skew/switch rate,
    RL step time & tail straggler ratio, and fairness audit status.
  - Emits a verifiable SHA256SUMS manifest covering every input JSON and output file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


CSV_COLUMNS = [
    "label",
    "source",
    "requests_per_s",
    "output_tokens_per_s",
    "prompt_tokens_per_s",
    "ttft_mean_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "e2e_mean_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "itl_mean_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "itl_p99_ms",
    "linker_ssd_stall_s",
    "dram_util_mean",
    "dram_util_max",
    "dram_evicted_tokens",
    "dram_evicted_bytes",
    "block_device_read_bytes",
    "block_device_write_bytes",
    "block_device_read_ratio",
    "ssd_hit_share_of_l2_l3",
    "ssd_hit_share_net_inference",
    "engine_cache_hit_ratio",
    "recompute_ratio",
    "queue_wait_mean_s",
    "tp0_input_overhead_s",
    "worker_load_skew_max_over_min",
    "worker_switch_rate",
    "rl_step_time_mean_s",
    "rl_tail_straggler_mean",
    "eviction_policy",
    "physical_nvme_verified",
    "bucket_discard_failures",
    "fairness_warning_count",
    "requests_sha256",
    "report_file",
    "report_sha256",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_reports(inputs: list[Path]) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for item in inputs:
        if item.is_file():
            label = item.stem.replace("_parsed_metrics", "").replace("parsed_metrics", item.parent.name)
            found.append((label, item))
        elif item.is_dir():
            for p in sorted(item.rglob("*parsed_metrics.json")):
                label = p.stem.replace("_parsed_metrics", "")
                if not label or label == "parsed_metrics":
                    label = p.parent.name
                found.append((label, p))
        else:
            raise FileNotFoundError(f"Input path not found: {item}")
    return found


def flatten_report(label: str, path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    p = data["performance"]
    s = data.get("storage_and_engine") or {}
    f = data.get("fairness_audit") or {}
    rl = p.get("rl_rollout") or {}
    prov = data.get("provenance") or {}
    return {
        "label": label,
        "source": p.get("source"),
        "requests_per_s": p.get("requests_per_s"),
        "output_tokens_per_s": p.get("output_tokens_per_s"),
        "prompt_tokens_per_s": p.get("prompt_tokens_per_s"),
        "ttft_mean_ms": (p.get("ttft_ms") or {}).get("mean"),
        "ttft_p50_ms": (p.get("ttft_ms") or {}).get("p50"),
        "ttft_p95_ms": (p.get("ttft_ms") or {}).get("p95"),
        "ttft_p99_ms": (p.get("ttft_ms") or {}).get("p99"),
        "e2e_mean_ms": (p.get("e2e_ms") or {}).get("mean"),
        "e2e_p50_ms": (p.get("e2e_ms") or {}).get("p50"),
        "e2e_p95_ms": (p.get("e2e_ms") or {}).get("p95"),
        "e2e_p99_ms": (p.get("e2e_ms") or {}).get("p99"),
        "itl_mean_ms": (p.get("itl_ms") or {}).get("mean"),
        "itl_p50_ms": (p.get("itl_ms") or {}).get("p50"),
        "itl_p95_ms": (p.get("itl_ms") or {}).get("p95"),
        "itl_p99_ms": (p.get("itl_ms") or {}).get("p99"),
        "linker_ssd_stall_s": s.get("linker_ssd_stall_s"),
        "dram_util_mean": (s.get("dram_utilization") or {}).get("mean"),
        "dram_util_max": (s.get("dram_utilization") or {}).get("max"),
        "dram_evicted_tokens": s.get("dram_evicted_tokens"),
        "dram_evicted_bytes": s.get("dram_evicted_bytes"),
        "block_device_read_bytes": s.get("block_device_read_bytes"),
        "block_device_write_bytes": s.get("block_device_write_bytes"),
        "block_device_read_ratio": s.get("block_device_read_ratio"),
        "ssd_hit_share_of_l2_l3": s.get("ssd_hit_share_of_l2_l3"),
        "ssd_hit_share_net_inference": s.get("ssd_hit_share_net_inference"),
        "engine_cache_hit_ratio": s.get("engine_cache_hit_ratio"),
        "recompute_ratio": s.get("recompute_ratio"),
        "queue_wait_mean_s": s.get("queue_wait_mean_s"),
        "tp0_input_overhead_s": s.get("tp0_input_overhead_s"),
        "worker_load_skew_max_over_min": s.get("worker_load_skew_max_over_min"),
        "worker_switch_rate": s.get("worker_switch_rate"),
        "rl_step_time_mean_s": (rl.get("step_time_s") or {}).get("mean"),
        "rl_tail_straggler_mean": (rl.get("tail_straggler_ratio") or {}).get("mean"),
        "eviction_policy": f.get("eviction_policy"),
        "physical_nvme_verified": f.get("physical_nvme_verified"),
        "bucket_discard_failures": (f.get("bucket_discard") or {}).get("failures"),
        "fairness_warning_count": len(f.get("warnings") or []),
        "requests_sha256": prov.get("requests_sha256"),
        "report_file": str(path),
        "report_sha256": sha256_file(path),
    }


def _fmt(val: Any, scale: float = 1.0, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{float(val) * scale:.{digits}f}{suffix}"


def _fmt_delta(base: Any, cur: Any) -> str:
    if base is None or cur is None or float(base) <= 0:
        return ""
    pct = (float(cur) / float(base) - 1.0) * 100.0
    return f" ({pct:+.1f}%)"


def render_markdown(rows: list[dict[str, Any]], baseline_label: str | None) -> str:
    base = next((r for r in rows if r["label"] == baseline_label), None) if baseline_label else None
    lines = [
        "# Benchmark Results Summary",
        "",
        "| Run | req/s | out tok/s | TTFT mean/p50/p95/p99 (s) | E2E mean/p50/p95/p99 (s) | ITL p50/p95/p99 (ms) | Linker Stall (s) | SSD Hit (raw/net) | NVMe Rd (GB) | Evict tok | Recomp | Skew | Switch | RL Step (s) | Evict Pol | Warnings |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in rows:
        def d(col: str) -> str:
            if base is None or r is base:
                return ""
            return _fmt_delta(base.get(col), r.get(col))

        ttft_delta = d("ttft_p95_ms")
        ttft = " / ".join(
            _fmt(r[f"ttft_{k}_ms"], 1e-3, 2) for k in ("mean", "p50", "p95", "p99")
        ) + (f" [p95{ttft_delta}]" if ttft_delta else "")
        e2e = " / ".join(
            _fmt(r[f"e2e_{k}_ms"], 1e-3, 2) for k in ("mean", "p50", "p95", "p99")
        )
        itl = " / ".join(
            _fmt(r[f"itl_{k}_ms"], 1.0, 1) for k in ("p50", "p95", "p99")
        )
        ssd_share = f"{_fmt(r['ssd_hit_share_of_l2_l3'], 100.0, 1, '%')} / {_fmt(r['ssd_hit_share_net_inference'], 100.0, 1, '%')}"
        lines.append(
            f"| `{r['label']}` "
            f"| {_fmt(r['requests_per_s'], 1.0, 4)}{d('requests_per_s')} "
            f"| {_fmt(r['output_tokens_per_s'], 1.0, 2)}{d('output_tokens_per_s')} "
            f"| {ttft} "
            f"| {e2e} "
            f"| {itl} "
            f"| {_fmt(r['linker_ssd_stall_s'], 1.0, 1)}{d('linker_ssd_stall_s')} "
            f"| {ssd_share} "
            f"| {_fmt(r['block_device_read_bytes'], 1e-9, 1)} "
            f"| {_fmt(r['dram_evicted_tokens'], 1e-6, 2, 'M')} "
            f"| {_fmt(r['recompute_ratio'], 100.0, 1, '%')} "
            f"| {_fmt(r['worker_load_skew_max_over_min'], 1.0, 3)} "
            f"| {_fmt(r['worker_switch_rate'], 100.0, 1, '%')} "
            f"| {_fmt(r['rl_step_time_mean_s'], 1.0, 1)}{d('rl_step_time_mean_s')} "
            f"| `{r['eviction_policy'] or '-'}` "
            f"| {r['fairness_warning_count']} |"
        )
    lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append("| Run | `requests_sha256` | `report_sha256` |")
    lines.append("|---|---|---|")
    for r in rows:
        req_sha = (r["requests_sha256"] or "-")[:16]
        rep_sha = (r["report_sha256"] or "-")[:16]
        lines.append(f"| `{r['label']}` | `{req_sha}...` | `{rep_sha}...` |")
    lines.append("")
    return "\n".join(lines)


def write_sha256sums(paths: list[Path], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for p in paths:
        try:
            rel = p.resolve().relative_to(out_path.resolve().parent)
        except ValueError:
            rel = p
        lines.append(f"{sha256_file(p)}  {rel}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="parsed_metrics.json files or directories containing them")
    parser.add_argument("--baseline-label", default=None, help="Run label used as denominator for relative %% deltas")
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-sha256sums", type=Path, default=None, help="Optional SHA256SUMS manifest path")
    args = parser.parse_args()

    reports = discover_reports(args.inputs)
    if not reports:
        raise SystemExit("No parsed_metrics.json files found in inputs")
    rows = [flatten_report(label, path) for label, path in reports]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    md = render_markdown(rows, args.baseline_label)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")

    if args.out_sha256sums:
        manifest_inputs = [path for _, path in reports] + [args.out_csv, args.out_md]
        write_sha256sums(manifest_inputs, args.out_sha256sums)
    print(json.dumps({"rows": len(rows), "out_md": str(args.out_md), "out_csv": str(args.out_csv)}, indent=2))


if __name__ == "__main__":
    main()
