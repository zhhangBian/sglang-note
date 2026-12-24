#!/usr/bin/env python3
"""Aggregate TokenOrchestrator parsed_metrics.json artifacts into Markdown, CSV, and SHA256SUMS.

Follows `research-area-standard/standard.md`:
  - Reports throughput (req/s, prompt/out/total tok/s), E2E/TTFT/TPOT/ITL
    (mean/p50/p95/p99), Linker SSD stall, DRAM utilization & eviction cycles/keys/tokens,
    soft-pin keys, promotion bytes, physical block-device read/write bytes & read amp,
    L1/L2/L3 hit rates, raw + net-inference SSD hit share, prefetch counters,
    recompute ratio/fallback tokens, worker skew/switch rate, RL step time & tail
    straggler ratio, and fairness audit status.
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
    "prompt_tokens_per_s",
    "output_tokens_per_s",
    "total_tokens_per_s",
    "ttft_mean_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "e2e_mean_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "tpot_mean_ms",
    "tpot_p50_ms",
    "tpot_p95_ms",
    "tpot_p99_ms",
    "itl_mean_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "itl_p99_ms",
    "linker_ssd_stall_s",
    "dram_util_mean",
    "dram_util_max",
    "dram_evicted_tokens",
    "dram_evicted_bytes",
    "master_successful_evictions",
    "master_evicted_keys_mem",
    "master_soft_pin_key_count_max",
    "master_soft_pin_key_count_mean",
    "master_promotion_completed_bytes",
    "block_device_read_bytes",
    "block_device_write_bytes",
    "block_device_read_ratio",
    "nvme_read_amp",
    "ssd_hit_share_of_l2_l3",
    "ssd_hit_share_net_inference",
    "l1_cache_hit_ratio",
    "l2_cache_hit_ratio",
    "l3_cache_hit_ratio",
    "engine_cache_hit_ratio",
    "recompute_ratio",
    "recompute_fallback_tokens",
    "prefetched_tokens",
    "prefetch_deferred_tokens",
    "prefetch_unfulfilled_tokens",
    "prefetch_hit_tokens",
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

    prompt_tps = p.get("prompt_tokens_per_s")
    out_tps = p.get("output_tokens_per_s")
    total_tps = p.get("total_tokens_per_s")
    if total_tps is None and prompt_tps is not None and out_tps is not None:
        total_tps = round(float(prompt_tps) + float(out_tps), 4)

    blk_r = s.get("block_device_read_bytes")
    blk_w = s.get("block_device_write_bytes")
    proc_r = s.get("process_io_read_bytes")
    proc_w = s.get("process_io_write_bytes")
    dram_hit = s.get("master_dram_hit_bytes")
    ssd_hit = s.get("master_ssd_hit_bytes")

    blk_ratio = s.get("block_device_read_ratio")
    if blk_ratio is None and blk_r is not None and proc_r is not None and float(proc_r) > 0:
        blk_ratio = round(float(blk_r) / float(proc_r), 4)

    nvme_read_amp = s.get("nvme_read_amp")
    if nvme_read_amp is None and blk_r is not None and ssd_hit is not None and float(ssd_hit) > 0:
        nvme_read_amp = round(float(blk_r) / float(ssd_hit), 4)

    ssd_hit_net = s.get("ssd_hit_share_net_inference")
    if ssd_hit_net is None and ssd_hit is not None and dram_hit is not None:
        wt = blk_w if blk_w is not None else proc_w
        if wt is not None:
            net_dram = max(0.0, float(dram_hit) - float(wt))
            denom = net_dram + float(ssd_hit)
            ssd_hit_net = round(float(ssd_hit) / denom, 4) if denom > 0 else None

    l1_hit = s.get("l1_cache_hit_ratio")
    if l1_hit is None:
        l1_hit = s.get("gpu_cache_hit_ratio")

    tpot = p.get("tpot_ms") or {}
    return {
        "label": label,
        "source": p.get("source"),
        "requests_per_s": p.get("requests_per_s"),
        "prompt_tokens_per_s": prompt_tps,
        "output_tokens_per_s": out_tps,
        "total_tokens_per_s": total_tps,
        "ttft_mean_ms": (p.get("ttft_ms") or {}).get("mean"),
        "ttft_p50_ms": (p.get("ttft_ms") or {}).get("p50"),
        "ttft_p95_ms": (p.get("ttft_ms") or {}).get("p95"),
        "ttft_p99_ms": (p.get("ttft_ms") or {}).get("p99"),
        "e2e_mean_ms": (p.get("e2e_ms") or {}).get("mean"),
        "e2e_p50_ms": (p.get("e2e_ms") or {}).get("p50"),
        "e2e_p95_ms": (p.get("e2e_ms") or {}).get("p95"),
        "e2e_p99_ms": (p.get("e2e_ms") or {}).get("p99"),
        "tpot_mean_ms": tpot.get("mean"),
        "tpot_p50_ms": tpot.get("p50"),
        "tpot_p95_ms": tpot.get("p95"),
        "tpot_p99_ms": tpot.get("p99"),
        "itl_mean_ms": (p.get("itl_ms") or {}).get("mean"),
        "itl_p50_ms": (p.get("itl_ms") or {}).get("p50"),
        "itl_p95_ms": (p.get("itl_ms") or {}).get("p95"),
        "itl_p99_ms": (p.get("itl_ms") or {}).get("p99"),
        "linker_ssd_stall_s": s.get("linker_ssd_stall_s"),
        "dram_util_mean": (s.get("dram_utilization") or {}).get("mean"),
        "dram_util_max": (s.get("dram_utilization") or {}).get("max"),
        "dram_evicted_tokens": s.get("dram_evicted_tokens"),
        "dram_evicted_bytes": s.get("dram_evicted_bytes"),
        "master_successful_evictions": s.get("master_successful_evictions"),
        "master_evicted_keys_mem": s.get("master_evicted_keys_mem"),
        "master_soft_pin_key_count_max": s.get("master_soft_pin_key_count_max"),
        "master_soft_pin_key_count_mean": s.get("master_soft_pin_key_count_mean"),
        "master_promotion_completed_bytes": s.get("master_promotion_completed_bytes"),
        "block_device_read_bytes": blk_r,
        "block_device_write_bytes": blk_w,
        "block_device_read_ratio": blk_ratio,
        "nvme_read_amp": nvme_read_amp,
        "ssd_hit_share_of_l2_l3": s.get("ssd_hit_share_of_l2_l3"),
        "ssd_hit_share_net_inference": ssd_hit_net,
        "l1_cache_hit_ratio": l1_hit,
        "l2_cache_hit_ratio": s.get("l2_cache_hit_ratio"),
        "l3_cache_hit_ratio": s.get("l3_cache_hit_ratio"),
        "engine_cache_hit_ratio": s.get("engine_cache_hit_ratio"),
        "recompute_ratio": s.get("recompute_ratio"),
        "recompute_fallback_tokens": s.get("recompute_fallback_tokens"),
        "prefetched_tokens": s.get("prefetched_tokens"),
        "prefetch_deferred_tokens": s.get("prefetch_deferred_tokens"),
        "prefetch_unfulfilled_tokens": s.get("prefetch_unfulfilled_tokens"),
        "prefetch_hit_tokens": s.get("prefetch_hit_tokens"),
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


def _fmt_int(val: Any) -> str:
    if val is None:
        return "-"
    return f"{int(round(float(val))):,}"


def _fmt_bool(val: Any) -> str:
    if val is None:
        return "-"
    return "yes" if bool(val) else "no"


def _fmt_delta(base: Any, cur: Any) -> str:
    if base is None or cur is None or float(base) <= 0:
        return ""
    pct = (float(cur) / float(base) - 1.0) * 100.0
    return f" ({pct:+.1f}%)"


def render_markdown(rows: list[dict[str, Any]], baseline_label: str | None) -> str:
    base = next((r for r in rows if r["label"] == baseline_label), None) if baseline_label else None

    def d(r: dict[str, Any], col: str) -> str:
        if base is None or r is base:
            return ""
        return _fmt_delta(base.get(col), r.get(col))

    lines = [
        "# Benchmark Results Summary",
        "",
        "## Serving Performance",
        "",
        "| Run | req/s | prompt tok/s | out tok/s | total tok/s | TTFT mean/p50/p95/p99 (s) | E2E mean/p50/p95/p99 (s) | TPOT mean/p50/p95/p99 (ms) | ITL mean/p50/p95/p99 (ms) | RL Step (s) / Straggler |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ttft_delta = d(r, "ttft_p95_ms")
        ttft = " / ".join(
            _fmt(r[f"ttft_{k}_ms"], 1e-3, 2) for k in ("mean", "p50", "p95", "p99")
        ) + (f" [p95{ttft_delta}]" if ttft_delta else "")
        e2e_delta = d(r, "e2e_p95_ms")
        e2e = " / ".join(
            _fmt(r[f"e2e_{k}_ms"], 1e-3, 2) for k in ("mean", "p50", "p95", "p99")
        ) + (f" [p95{e2e_delta}]" if e2e_delta else "")
        tpot = " / ".join(
            _fmt(r[f"tpot_{k}_ms"], 1.0, 1) for k in ("mean", "p50", "p95", "p99")
        )
        itl = " / ".join(
            _fmt(r[f"itl_{k}_ms"], 1.0, 1) for k in ("mean", "p50", "p95", "p99")
        )
        rl_cell = f"{_fmt(r['rl_step_time_mean_s'], 1.0, 1)}{d(r, 'rl_step_time_mean_s')} / {_fmt(r['rl_tail_straggler_mean'], 1.0, 3)}"
        lines.append(
            f"| `{r['label']}` "
            f"| {_fmt(r['requests_per_s'], 1.0, 4)}{d(r, 'requests_per_s')} "
            f"| {_fmt(r['prompt_tokens_per_s'], 1.0, 1)} "
            f"| {_fmt(r['output_tokens_per_s'], 1.0, 2)}{d(r, 'output_tokens_per_s')} "
            f"| {_fmt(r['total_tokens_per_s'], 1.0, 1)}{d(r, 'total_tokens_per_s')} "
            f"| {ttft} "
            f"| {e2e} "
            f"| {tpot} "
            f"| {itl} "
            f"| {rl_cell} |"
        )
    lines.extend([
        "",
        "## Storage, KVCache & Fairness",
        "",
        "| Run | L1/L2/L3 Hit | SSD Hit (raw/net) | DRAM Util (mean/max) | Evict cyc/keys/tok | SoftPin (max/mean) | Promo (GB) | NVMe R/W (GB) & amp | Linker Stall (s) | Prefetch tok (tot/hit) | Recomp / Fallback tok | Skew / Switch | Evict Pol / NVMe OK / Warn |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for r in rows:
        tier_hit = f"{_fmt(r['l1_cache_hit_ratio'], 100.0, 1, '%')} / {_fmt(r['l2_cache_hit_ratio'], 100.0, 1, '%')} / {_fmt(r['l3_cache_hit_ratio'], 100.0, 1, '%')}"
        ssd_share = f"{_fmt(r['ssd_hit_share_of_l2_l3'], 100.0, 1, '%')} / {_fmt(r['ssd_hit_share_net_inference'], 100.0, 1, '%')}"
        dram_util = f"{_fmt(r['dram_util_mean'], 100.0, 1, '%')} / {_fmt(r['dram_util_max'], 100.0, 1, '%')}"
        evict = f"{_fmt_int(r['master_successful_evictions'])} / {_fmt_int(r['master_evicted_keys_mem'])} / {_fmt(r['dram_evicted_tokens'], 1e-6, 2, 'M')}"
        soft_pin = f"{_fmt_int(r['master_soft_pin_key_count_max'])} / {_fmt(r['master_soft_pin_key_count_mean'], 1.0, 1)}"
        nvme_io = f"{_fmt(r['block_device_read_bytes'], 1e-9, 1)} / {_fmt(r['block_device_write_bytes'], 1e-9, 1)} ({_fmt(r['nvme_read_amp'], 1.0, 2, 'x')})"
        pf = f"{_fmt_int(r['prefetched_tokens'])} / {_fmt_int(r['prefetch_hit_tokens'])}"
        recomp = f"{_fmt(r['recompute_ratio'], 100.0, 1, '%')} / {_fmt_int(r['recompute_fallback_tokens'])}"
        skew_sw = f"{_fmt(r['worker_load_skew_max_over_min'], 1.0, 3)} / {_fmt(r['worker_switch_rate'], 100.0, 1, '%')}"
        audit = f"`{r['eviction_policy'] or '-'}` / {_fmt_bool(r['physical_nvme_verified'])} / {r['fairness_warning_count']}"
        lines.append(
            f"| `{r['label']}` "
            f"| {tier_hit} "
            f"| {ssd_share} "
            f"| {dram_util} "
            f"| {evict} "
            f"| {soft_pin} "
            f"| {_fmt(r['master_promotion_completed_bytes'], 1e-9, 1)} "
            f"| {nvme_io} "
            f"| {_fmt(r['linker_ssd_stall_s'], 1.0, 1)}{d(r, 'linker_ssd_stall_s')} "
            f"| {pf} "
            f"| {recomp} "
            f"| {skew_sw} "
            f"| {audit} |"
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
