#!/usr/bin/env python3
"""Unified benchmark metrics parser for TokenOrchestrator.

Supports:
  1. AIPerf/AgentX replay run directories containing:
       agentx/profile_export.jsonl, telemetry.jsonl, lifecycle.jsonl, launch.json
  2. RL Rollout replay run directories containing:
       rl_requests.jsonl, rl_steps.jsonl, lifecycle.jsonl, run_manifest.json

Outputs a structured JSON report (and optional flat CSV row) with full
distribution statistics (mean, p50, p95, p99, max), Linker SSD stall time,
DRAM utilization & eviction, physical SSD read/write bytes, recompute ratio,
RL step time, page-cache discard audit, and SHA-256 provenance.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


METRIC_RE = re.compile(r"^([^\s{]+)(\{[^}]*\})?\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
DISCARD_RE = re.compile(r"TOKENCAKE_BUCKET_DISCARD\s+pid=(\d+)\s+reads=(\d+)\s+bytes=(\d+)\s+failures=(\d+)")

PROM_NAMES = {
    "sglang:hicache_host_used_tokens",
    "sglang:hicache_host_total_tokens",
    "sglang:num_queue_reqs",
    "sglang:num_running_reqs",
    "sglang:num_used_tokens",
    "sglang:prompt_tokens_total",
    "sglang:prompt_tokens_histogram_sum",
    "sglang:uncached_prompt_tokens_histogram_sum",
    "sglang:generation_tokens_total",
    "sglang:generation_tokens_histogram_sum",
    "sglang:num_requests_total",
    "sglang:cached_tokens_total",
    "sglang:prefill_effective_tokens_total",
    "sglang:load_back_tokens_total",
    "sglang:prefetched_tokens_total",
    "sglang:evicted_tokens_total",
    "sglang:hicache_backup_tokens_total",
    "sglang:hicache_backup_bytes_total",
    "sglang:hicache_dropped_tokens_total",
    "sglang:storage_prefetch_deferred_tokens_total",
    "sglang:storage_prefetch_unfulfilled_tokens_total",
    "sglang:storage_prefetch_hit_tokens_total",
    "sglang:linker_ssd_stall_seconds_total",
    "sglang:linker_forward_wait_seconds_sum",
    "sglang:linker_forward_wait_seconds_count",
    "sglang:linker_offload_duration_seconds_sum",
    "sglang:linker_offload_duration_seconds_count",
    "sglang:hicache_duplicate_reclaimed_tokens_total",
    "sglang:recompute_fallback_tokens_total",
    "sglang:queue_wait_seconds_sum",
    "sglang:queue_wait_seconds_count",
    "sglang:queue_time_seconds_sum",
    "sglang:queue_time_seconds_count",
    "sglang:request_time_per_output_token_seconds_sum",
    "sglang:request_time_per_output_token_seconds_count",
    "sglang:tp0_input_processing_seconds_total",
    "sglang:scheduler_stage_seconds_total",
    "master_offload_enqueued_total",
    "master_offload_completed_total",
    "master_dram_evicted_bytes_total",
    "master_evicted_size_bytes_mem",
    "master_allocated_bytes",
    "master_total_capacity_bytes",
    "master_allocated_file_size_bytes",
    "master_ssd_read_bytes_total",
    "master_ssd_write_bytes_total",
    "master_dram_hit_bytes_total",
    "master_ssd_hit_bytes_total",
    "mem_cache_hit_bytes_total",
    "file_cache_hit_bytes_total",
    "mem_cache_hit_nums_",
    "file_cache_hit_nums_",
    "master_successful_evictions_total",
    "master_evicted_key_count_mem",
    "master_evicted_key_count",
    "master_evict_disk_replica_requests_total",
    "master_promotion_completed_bytes_total",
    "master_soft_pin_key_count",
}


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dist_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    s = sorted(values)
    n = len(s)

    def pct(q: float) -> float:
        idx = max(0, min(n - 1, math.ceil(q * n) - 1))
        return round(s[idx], 4)

    return {
        "n": n,
        "mean": round(sum(s) / n, 4),
        "p50": pct(0.50),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": round(s[-1], 4),
    }


def parse_prom(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        m = METRIC_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        if name in PROM_NAMES:
            labels = m.group(2) or ""
            out[name + labels] = float(m.group(3))
    return out


def sum_by_base(
    samples: dict[str, float],
    base: str,
    tp_rank_zero_only: bool = False,
    required_label: str | None = None,
) -> float | None:
    vals = [
        v for k, v in samples.items()
        if k.split("{", 1)[0] == base
        and (not tp_rank_zero_only or "tp_rank=" not in k or 'tp_rank="0"' in k)
        and (required_label is None or required_label in k)
    ]
    return sum(vals) if vals else None


def parse_aiperf_window(journal: Path, duration: float | None, stabilize: float) -> tuple[int | None, int | None]:
    if not journal.is_file() or duration is None:
        return None, None
    phases: dict[str, int] = {}
    with journal.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("phase") == "profiling" and ev.get("kind") in {
                "phase_start", "phase_send_complete", "phase_complete",
            }:
                phases[ev["kind"]] = int(ev["unix_ns"])
    start = phases.get("phase_start")
    if start is None:
        return None, None
    stop = start + round(duration * 1e9)
    return start + round(stabilize * 1e9), stop


def metric_val(row: dict[str, Any], key: str, unit: str) -> float | None:
    m = row.get("metrics", {}).get(key)
    if not m:
        return None
    if m.get("unit") != unit:
        raise ValueError(f"Expected unit {unit} for {key}, got {m.get('unit')}")
    return float(m["value"]) if m.get("value") is not None else None


def parse_aiperf_profile(path: Path, start_ns: int | None, stop_ns: int | None) -> dict[str, Any]:
    ttft_ms: list[float] = []
    e2e_ms: list[float] = []
    tpot_ms: list[float] = []
    itl_ms: list[float] = []
    completed_out_tokens = 0
    completed_prompt_tokens = 0
    completions_in_window = 0
    arrivals_in_window = 0
    failed = 0
    min_ns = max_ns = None

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            meta = row.get("metadata", {})
            phase = meta.get("phase_kind", meta.get("benchmark_phase"))
            if phase is not None and phase != "profiling":
                continue
            first = meta.get("request_start_ns")
            last = meta.get("request_end_ns")
            if first is not None:
                min_ns = first if min_ns is None else min(min_ns, first)
            if last is not None:
                max_ns = last if max_ns is None else max(max_ns, last)

            entered = first is not None and (start_ns is None or first >= start_ns) and (stop_ns is None or first < stop_ns)
            ended = last is not None and (start_ns is None or last >= start_ns) and (stop_ns is None or last < stop_ns)
            if entered:
                arrivals_in_window += 1
            out_tok = metric_val(row, "usage_completion_tokens", "tokens")
            in_tok = metric_val(row, "usage_prompt_tokens", "tokens")
            is_err = bool(row.get("error") or meta.get("was_cancelled") or meta.get("context_overflow_skip"))
            if is_err or out_tok is None or out_tok <= 0 or last is None:
                if entered:
                    failed += 1
                continue
            if ended:
                completions_in_window += 1
                completed_out_tokens += int(out_tok)
                if in_tok is not None:
                    completed_prompt_tokens += int(in_tok)
            if entered:
                ttft_v = metric_val(row, "time_to_first_token", "ms")
                e2e_v = metric_val(row, "request_latency", "ms")
                tpot_v = metric_val(row, "time_per_output_token", "ms")
                itl_v = metric_val(row, "inter_token_latency", "ms")
                if ttft_v is not None:
                    ttft_ms.append(ttft_v)
                if e2e_v is not None:
                    e2e_ms.append(e2e_v)
                if tpot_v is not None:
                    tpot_ms.append(tpot_v)
                elif e2e_v is not None and ttft_v is not None and out_tok > 1:
                    tpot_ms.append(max(0.0, (e2e_v - ttft_v) / (out_tok - 1.0)))
                if itl_v is not None:
                    itl_ms.append(itl_v)

    w_start = start_ns if start_ns is not None else min_ns
    w_stop = stop_ns if stop_ns is not None else max_ns
    duration_s = ((w_stop - w_start) / 1e9) if (w_start is not None and w_stop is not None and w_stop > w_start) else None
    total_tok = completed_prompt_tokens + completed_out_tokens
    return {
        "source": "aiperf",
        "window_unix_ns": [w_start, w_stop],
        "duration_s": round(duration_s, 4) if duration_s else None,
        "arrivals_in_window": arrivals_in_window,
        "completions_in_window": completions_in_window,
        "failed_or_censored_arrivals": failed,
        "requests_per_s": round(completions_in_window / duration_s, 4) if duration_s else None,
        "output_tokens_per_s": round(completed_out_tokens / duration_s, 4) if duration_s else None,
        "prompt_tokens_per_s": round(completed_prompt_tokens / duration_s, 4) if duration_s else None,
        "total_tokens_per_s": round(total_tok / duration_s, 4) if duration_s else None,
        "ttft_ms": dist_stats(ttft_ms),
        "e2e_ms": dist_stats(e2e_ms),
        "tpot_ms": dist_stats(tpot_ms),
        "itl_ms": dist_stats(itl_ms),
    }


def parse_rl_requests(req_path: Path, steps_path: Path | None) -> dict[str, Any]:
    ttft_ms: list[float] = []
    e2e_ms: list[float] = []
    tpot_ms: list[float] = []
    itl_ms: list[float] = []
    out_total = 0
    in_total = 0
    failed = 0
    completed = 0
    min_ns = max_ns = None
    with req_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            s = r.get("request_start_ns")
            e = r.get("request_end_ns")
            if s is not None:
                min_ns = s if min_ns is None else min(min_ns, s)
            if e is not None:
                max_ns = e if max_ns is None else max(max_ns, e)
            if r.get("error"):
                failed += 1
                continue
            completed += 1
            in_total += int(r.get("prompt_tokens", 0))
            out_tok = int(r.get("completion_tokens", 0))
            out_total += out_tok
            ttft_v = float(r["ttft_ms"]) if r.get("ttft_ms") is not None else None
            e2e_v = float(r["e2e_ms"]) if r.get("e2e_ms") is not None else None
            if ttft_v is not None:
                ttft_ms.append(ttft_v)
            if e2e_v is not None:
                e2e_ms.append(e2e_v)
            if r.get("tpot_ms") is not None:
                tpot_ms.append(float(r["tpot_ms"]))
            elif e2e_v is not None and ttft_v is not None and out_tok > 1:
                tpot_ms.append(max(0.0, (e2e_v - ttft_v) / (out_tok - 1.0)))
            if isinstance(r.get("itl_samples_ms"), list):
                itl_ms.extend(float(x) for x in r["itl_samples_ms"])
            elif r.get("itl_ms") is not None:
                itl_ms.append(float(r["itl_ms"]))
    duration_s = ((max_ns - min_ns) / 1e9) if (min_ns is not None and max_ns is not None and max_ns > min_ns) else None

    rl_summary = None
    if steps_path and steps_path.is_file():
        steps = [json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        step_times = [float(s["step_time_s"]) for s in steps]
        stragglers = [float(s["tail_straggler_ratio"]) for s in steps if s.get("tail_straggler_ratio") is not None]
        rl_summary = {
            "step_count": len(steps),
            "step_time_s": dist_stats(step_times),
            "tail_straggler_ratio": dist_stats(stragglers),
            "early_stop_count": sum(int(s.get("early_stop_count", 0)) for s in steps),
            "hot_group_dispatches": sum(int(s.get("hot_group_dispatches", 0)) for s in steps),
            "cold_group_throttles": sum(int(s.get("cold_group_throttles", 0)) for s in steps),
            "feedback_headers_seen": sum(int(s.get("feedback_headers_seen", 0)) for s in steps),
            "suppress_l3_emitted_steps": sum(1 for s in steps if s.get("suppress_l3_emitted")),
            "per_step": steps,
        }

    return {
        "source": "rl_rollout",
        "window_unix_ns": [min_ns, max_ns],
        "duration_s": round(duration_s, 4) if duration_s else None,
        "arrivals_in_window": completed + failed,
        "completions_in_window": completed,
        "failed_or_censored_arrivals": failed,
        "requests_per_s": round(completed / duration_s, 4) if duration_s else None,
        "output_tokens_per_s": round(out_total / duration_s, 4) if duration_s else None,
        "prompt_tokens_per_s": round(in_total / duration_s, 4) if duration_s else None,
        "total_tokens_per_s": round((in_total + out_total) / duration_s, 4) if duration_s else None,
        "ttft_ms": dist_stats(ttft_ms),
        "e2e_ms": dist_stats(e2e_ms),
        "tpot_ms": dist_stats(tpot_ms),
        "itl_ms": dist_stats(itl_ms),
        "rl_rollout": rl_summary,
    }


def parse_telemetry(path: Path, start_ns: int | None, stop_ns: int | None) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False}
    samples = 0
    errors = 0
    router_samples = 0
    dram_utils: list[float] = []
    master_dram_utils: list[float] = []
    worker_series: dict[str, dict[str, list[float]]] = {}
    store_series: dict[str, list[float]] = {}
    blk_read: list[float] = []
    blk_write: list[float] = []
    eng_disk_read: list[float] = []
    eng_disk_write: list[float] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ts = row.get("unix_ns")
            if ts is not None and start_ns is not None and ts < start_ns:
                continue
            if ts is not None and stop_ns is not None and ts >= stop_ns:
                continue
            samples += 1
            if "error" in row:
                errors += 1
                continue
            if "block_device_read_bytes" in row:
                blk_read.append(float(row["block_device_read_bytes"]))
            if "block_device_write_bytes" in row:
                blk_write.append(float(row["block_device_write_bytes"]))
            if "router_metrics" in row:
                router_samples += 1
            if "engine_disk_read_bytes" in row:
                eng_disk_read.append(float(row["engine_disk_read_bytes"]))
            if "engine_disk_write_bytes" in row:
                eng_disk_write.append(float(row["engine_disk_write_bytes"]))

            if "store_metrics" in row:
                sm = parse_prom(row["store_metrics"])
                for base in (
                    "master_dram_evicted_bytes_total",
                    "master_evicted_size_bytes_mem",
                    "master_allocated_bytes",
                    "master_total_capacity_bytes",
                    "master_allocated_file_size_bytes",
                    "master_ssd_read_bytes_total",
                    "master_ssd_write_bytes_total",
                    "master_dram_hit_bytes_total",
                    "master_ssd_hit_bytes_total",
                    "mem_cache_hit_bytes_total",
                    "file_cache_hit_bytes_total",
                    "mem_cache_hit_nums_",
                    "file_cache_hit_nums_",
                    "master_successful_evictions_total",
                    "master_evicted_key_count_mem",
                    "master_evicted_key_count",
                    "master_evict_disk_replica_requests_total",
                    "master_promotion_completed_bytes_total",
                    "master_soft_pin_key_count",
                    "master_offload_enqueued_total",
                    "master_offload_completed_total",
                ):
                    val = sum_by_base(sm, base)
                    if val is not None:
                        store_series.setdefault(base, []).append(val)
                # Direct Linker mode exposes DRAM occupancy on Mooncake Master rather than HiCache gauges.
                m_alloc = sum_by_base(sm, "master_allocated_bytes")
                m_cap = sum_by_base(sm, "master_total_capacity_bytes")
                if m_alloc is not None and m_cap and m_cap > 0:
                    master_dram_utils.append(m_alloc / m_cap)

            wstats = row.get("worker_stats")
            if wstats is None and "engine_metrics" in row:
                wstats = [{"metrics": row["engine_metrics"], "disk_read_bytes": row.get("engine_disk_read_bytes", 0)}]
            for idx, ws in enumerate(wstats or []):
                wid = str(idx)
                em = parse_prom(ws.get("metrics", ""))
                bucket = worker_series.setdefault(wid, {})
                used = sum_by_base(em, "sglang:hicache_host_used_tokens", tp_rank_zero_only=True)
                total = sum_by_base(em, "sglang:hicache_host_total_tokens", tp_rank_zero_only=True)
                if used is not None and total and total > 0:
                    dram_utils.append(used / total)
                for base in (
                    "sglang:prompt_tokens_total",
                    "sglang:prompt_tokens_histogram_sum",
                    "sglang:uncached_prompt_tokens_histogram_sum",
                    "sglang:generation_tokens_histogram_sum",
                    "sglang:cached_tokens_total",
                    "sglang:prefill_effective_tokens_total",
                    "sglang:evicted_tokens_total",
                    "sglang:prefetched_tokens_total",
                    "sglang:storage_prefetch_deferred_tokens_total",
                    "sglang:storage_prefetch_unfulfilled_tokens_total",
                    "sglang:storage_prefetch_hit_tokens_total",
                    "sglang:load_back_tokens_total",
                    "sglang:linker_ssd_stall_seconds_total",
                    "sglang:linker_forward_wait_seconds_sum",
                    "sglang:linker_forward_wait_seconds_count",
                    "sglang:linker_offload_duration_seconds_sum",
                    "sglang:linker_offload_duration_seconds_count",
                    "sglang:hicache_duplicate_reclaimed_tokens_total",
                    "sglang:recompute_fallback_tokens_total",
                    "sglang:queue_wait_seconds_sum",
                    "sglang:queue_wait_seconds_count",
                    "sglang:queue_time_seconds_sum",
                    "sglang:queue_time_seconds_count",
                    "sglang:request_time_per_output_token_seconds_sum",
                    "sglang:request_time_per_output_token_seconds_count",
                    "sglang:tp0_input_processing_seconds_total",
                    "sglang:num_requests_total",
                ):
                    val = sum_by_base(em, base, tp_rank_zero_only=True)
                    if val is not None:
                        bucket.setdefault(base, []).append(val)
                    if base in ("sglang:linker_ssd_stall_seconds_total", "sglang:linker_forward_wait_seconds_sum"):
                        rank_sum = sum_by_base(em, base, tp_rank_zero_only=False)
                        if rank_sum is not None:
                            bucket.setdefault(base + "_rank_sum", []).append(rank_sum)
                # Label-filtered engine counters (direct Linker / TP0 input overhead).
                dev_cached = sum_by_base(em, "sglang:cached_tokens_total", tp_rank_zero_only=True, required_label='cache_source="device"')
                if dev_cached is not None:
                    bucket.setdefault("sglang:cached_tokens_device", []).append(dev_cached)
                for mode in ("input", "device_hit", "host_hit", "storage_hit"):
                    mval = sum_by_base(
                        em, "sglang:prefill_effective_tokens_total",
                        tp_rank_zero_only=True, required_label=f'mode="{mode}"',
                    )
                    if mval is not None:
                        bucket.setdefault(f"sglang:prefill_effective_{mode}", []).append(mval)
                tp0_stage = sum_by_base(
                    em, "sglang:scheduler_stage_seconds_total",
                    tp_rank_zero_only=True, required_label='category="process_input_requests"',
                )
                if tp0_stage is not None:
                    bucket.setdefault("sglang:scheduler_stage_process_input_tp0", []).append(tp0_stage)

    def delta(series: list[float]) -> float | None:
        return round(series[-1] - series[0], 4) if len(series) >= 2 else None

    def sum_worker_delta(base: str) -> float | None:
        vals = [d for w in worker_series.values() if (d := delta(w.get(base, []))) is not None]
        return round(sum(vals), 4) if vals else None

    prompt_tok = sum_worker_delta("sglang:prompt_tokens_histogram_sum")
    if prompt_tok is None:
        prompt_tok = sum_worker_delta("sglang:prompt_tokens_total")
    cached_tok = sum_worker_delta("sglang:cached_tokens_total")
    device_cached_tok = sum_worker_delta("sglang:cached_tokens_device")
    prefill_eff_input = sum_worker_delta("sglang:prefill_effective_input")
    prefill_eff_dev = sum_worker_delta("sglang:prefill_effective_device_hit")
    prefill_eff_host = sum_worker_delta("sglang:prefill_effective_host_hit")
    prefill_eff_storage = sum_worker_delta("sglang:prefill_effective_storage_hit")
    eff_prefill = sum_worker_delta("sglang:uncached_prompt_tokens_histogram_sum")
    if eff_prefill is None:
        eff_prefill = prefill_eff_input if prefill_eff_input is not None else sum_worker_delta("sglang:prefill_effective_tokens_total")
    if device_cached_tok is None and prefill_eff_dev is not None:
        device_cached_tok = prefill_eff_dev
    if cached_tok is None and any(x is not None for x in (prefill_eff_dev, prefill_eff_host, prefill_eff_storage)):
        cached_tok = sum(x or 0.0 for x in (prefill_eff_dev, prefill_eff_host, prefill_eff_storage))
    recompute_fallback = sum_worker_delta("sglang:recompute_fallback_tokens_total")
    q_sum = sum_worker_delta("sglang:queue_time_seconds_sum")
    q_cnt = sum_worker_delta("sglang:queue_time_seconds_count")
    if q_sum is None or q_cnt is None:
        q_sum = sum_worker_delta("sglang:queue_wait_seconds_sum")
        q_cnt = sum_worker_delta("sglang:queue_wait_seconds_count")
    tp0_overhead = sum_worker_delta("sglang:scheduler_stage_process_input_tp0")
    if tp0_overhead is None:
        tp0_overhead = sum_worker_delta("sglang:tp0_input_processing_seconds_total")
    linker_wait = sum_worker_delta("sglang:linker_forward_wait_seconds_sum")
    linker_wait_rank_sum = sum_worker_delta("sglang:linker_forward_wait_seconds_sum_rank_sum")
    if linker_wait is None:
        linker_wait = sum_worker_delta("sglang:linker_ssd_stall_seconds_total")
        linker_wait_rank_sum = sum_worker_delta("sglang:linker_ssd_stall_seconds_total_rank_sum")

    worker_reqs = {
        wid: delta(w.get("sglang:num_requests_total", []))
        for wid, w in worker_series.items()
    }
    valid_wreqs = [v for v in worker_reqs.values() if v is not None and v > 0]
    load_skew = round(max(valid_wreqs) / min(valid_wreqs), 3) if len(valid_wreqs) >= 2 else None

    dram_hit = delta(store_series.get("mem_cache_hit_bytes_total", []))
    if dram_hit is None:
        dram_hit = delta(store_series.get("master_dram_hit_bytes_total", []))
    ssd_hit = delta(store_series.get("file_cache_hit_bytes_total", []))
    if ssd_hit is None:
        ssd_hit = delta(store_series.get("master_ssd_hit_bytes_total", []))
    ssd_hit_share = (
        round(ssd_hit / (dram_hit + ssd_hit), 4)
        if ssd_hit is not None and dram_hit is not None and (dram_hit + ssd_hit) > 0
        else None
    )
    blk_w_delta = delta(blk_write)
    proc_w_delta = delta(eng_disk_write)
    # Mooncake 0.3.14 also counts write-through offload reads in mem_cache_hit_bytes_total.
    write_through_bytes = blk_w_delta if blk_w_delta is not None else proc_w_delta
    if ssd_hit is not None and dram_hit is not None and write_through_bytes is not None:
        net_dram_hit = max(0.0, dram_hit - write_through_bytes)
        net_denom = net_dram_hit + ssd_hit
        ssd_hit_share_net = round(ssd_hit / net_denom, 4) if net_denom > 0 else None
        ssd_hit_share_net_method = "file_cache_hit / (max(0, mem_cache_hit - write_bytes) + file_cache_hit)"
    else:
        net_dram_hit = None
        ssd_hit_share_net = None
        ssd_hit_share_net_method = None
    proc_r_delta = delta(eng_disk_read)
    blk_r_delta = delta(blk_read)
    blk_read_ratio = (
        round(blk_r_delta / proc_r_delta, 4)
        if proc_r_delta is not None and proc_r_delta > 0 and blk_r_delta is not None
        else None
    )

    dram_evicted_bytes = delta(store_series.get("master_evicted_size_bytes_mem", []))
    if dram_evicted_bytes is None:
        dram_evicted_bytes = delta(store_series.get("master_dram_evicted_bytes_total", []))
    soft_pin_series = store_series.get("master_soft_pin_key_count", [])
    nvme_read_amp = (
        round(blk_r_delta / ssd_hit, 4)
        if blk_r_delta is not None and ssd_hit is not None and ssd_hit > 0
        else None
    )

    return {
        "available": True,
        "sample_count": samples,
        "router_metric_samples": router_samples,
        "collection_errors": errors,
        "dram_utilization": dist_stats(dram_utils if dram_utils else master_dram_utils),
        "dram_evicted_tokens": sum_worker_delta("sglang:evicted_tokens_total"),
        "dram_evicted_bytes": dram_evicted_bytes,
        "master_allocated_file_bytes": round(store_series["master_allocated_file_size_bytes"][-1], 4) if store_series.get("master_allocated_file_size_bytes") else None,
        "master_successful_evictions": delta(store_series.get("master_successful_evictions_total", [])),
        "master_evicted_keys_mem": delta(store_series.get("master_evicted_key_count_mem", [])),
        "master_evicted_keys_total": delta(store_series.get("master_evicted_key_count", [])),
        "master_promotion_completed_bytes": delta(store_series.get("master_promotion_completed_bytes_total", [])),
        "master_soft_pin_key_count_max": max(soft_pin_series) if soft_pin_series else None,
        "master_soft_pin_key_count_mean": round(sum(soft_pin_series) / len(soft_pin_series), 2) if soft_pin_series else None,
        "prefetched_tokens": sum_worker_delta("sglang:prefetched_tokens_total"),
        "prefetch_deferred_tokens": sum_worker_delta("sglang:storage_prefetch_deferred_tokens_total"),
        "prefetch_unfulfilled_tokens": sum_worker_delta("sglang:storage_prefetch_unfulfilled_tokens_total"),
        "prefetch_hit_tokens": sum_worker_delta("sglang:storage_prefetch_hit_tokens_total"),
        "l2_duplicate_reclaim_tokens": sum_worker_delta("sglang:hicache_duplicate_reclaimed_tokens_total"),
        "linker_ssd_stall_s": linker_wait,
        "linker_ssd_stall_s_rank_sum": linker_wait_rank_sum,
        "linker_offload_duration_s": sum_worker_delta("sglang:linker_offload_duration_seconds_sum"),
        "tp0_input_overhead_s": tp0_overhead,
        "queue_wait_mean_s": round(q_sum / q_cnt, 4) if (q_sum is not None and q_cnt and q_cnt > 0) else None,
        "process_io_read_bytes": proc_r_delta,
        "process_io_write_bytes": proc_w_delta,
        "block_device_read_bytes": blk_r_delta,
        "block_device_write_bytes": blk_w_delta,
        "block_device_read_ratio": blk_read_ratio,
        "nvme_read_amp": nvme_read_amp,
        "master_ssd_read_bytes": delta(store_series.get("master_ssd_read_bytes_total", [])),
        "master_ssd_write_bytes": delta(store_series.get("master_ssd_write_bytes_total", [])),
        "master_dram_hit_bytes": dram_hit,
        "master_dram_hit_bytes_net_inference": round(net_dram_hit, 4) if net_dram_hit is not None else None,
        "master_ssd_hit_bytes": ssd_hit,
        "ssd_hit_share_of_l2_l3": ssd_hit_share,
        "ssd_hit_share_net_inference": ssd_hit_share_net,
        "ssd_hit_share_net_inference_method": ssd_hit_share_net_method,
        "gpu_cache_hit_ratio": round(device_cached_tok / prompt_tok, 4) if (device_cached_tok is not None and prompt_tok and prompt_tok > 0) else None,
        "l1_cache_hit_ratio": round(device_cached_tok / prompt_tok, 4) if (device_cached_tok is not None and prompt_tok and prompt_tok > 0) else None,
        "l2_cache_hit_ratio": round(prefill_eff_host / prompt_tok, 4) if (prefill_eff_host is not None and prompt_tok and prompt_tok > 0) else None,
        "l3_cache_hit_ratio": round(prefill_eff_storage / prompt_tok, 4) if (prefill_eff_storage is not None and prompt_tok and prompt_tok > 0) else None,
        "engine_cache_hit_ratio": round(cached_tok / prompt_tok, 4) if (cached_tok is not None and prompt_tok and prompt_tok > 0) else None,
        "recompute_ratio": round(eff_prefill / prompt_tok, 4) if (eff_prefill is not None and prompt_tok and prompt_tok > 0) else None,
        "recompute_fallback_tokens": recompute_fallback,
        "recompute_fallback_ratio": round(recompute_fallback / prompt_tok, 4) if (recompute_fallback is not None and prompt_tok and prompt_tok > 0) else None,
        "worker_requests": worker_reqs,
        "worker_load_skew_max_over_min": load_skew,
    }


def parse_lifecycle_control_audit(lifecycle_path: Path) -> dict[str, Any]:
    """Audit /v1/kv/control HTTP statuses and cleanup errors in lifecycle.jsonl."""
    if not lifecycle_path.is_file():
        return {
            "available": False,
            "control_total": 0,
            "control_2xx": 0,
            "control_non_2xx": 0,
            "control_status_counts": {},
            "control_errors": 0,
            "cleanup_errors": 0,
        }
    total = 0
    ok = 0
    non_2xx = 0
    control_errors = 0
    cleanup_errors = 0
    status_counts: Counter[str] = Counter()
    with lifecycle_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = ev.get("kind")
            if kind == "control":
                total += 1
                status = ev.get("status")
                if status is None and isinstance(ev.get("reply"), dict):
                    status = 200 if ev["reply"].get("success") else 400
                status_counts[str(status)] += 1
                if isinstance(status, int) and 200 <= status < 300:
                    ok += 1
                else:
                    non_2xx += 1
            elif kind == "control_error":
                control_errors += 1
            elif kind == "cleanup_error":
                cleanup_errors += 1
    return {
        "available": True,
        "control_total": total,
        "control_2xx": ok,
        "control_non_2xx": non_2xx,
        "control_status_counts": dict(status_counts),
        "control_errors": control_errors,
        "cleanup_errors": cleanup_errors,
    }


def parse_bucket_discard_logs(run_dir: Path) -> dict[str, Any]:
    reads = 0
    bytes_total = 0
    failures = 0
    entries = 0
    for log_path in sorted(run_dir.rglob("*.log")):
        try:
            text = log_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in DISCARD_RE.finditer(text):
            entries += 1
            reads += int(m.group(2))
            bytes_total += int(m.group(3))
            failures += int(m.group(4))
    return {"entries": entries, "reads": reads, "bytes": bytes_total, "failures": failures}


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
ROUTER_ROUTE_RE = re.compile(
    r'request_id=(\S+)\s+method=POST\s+path=/v1/chat/completions.*?worker="(http://[^"]+)"'
)


def parse_worker_switch_rate(run_dir: Path) -> dict[str, Any]:
    """Compute consecutive-turn worker switch rate from events.jsonl or router.log + lifecycle.jsonl."""
    events_path = run_dir / "events.jsonl"
    router_log = run_dir / "router.log"
    lifecycle_path = run_dir / "lifecycle.jsonl"
    last_worker: dict[str, str] = {}
    pairs = 0
    switches = 0
    source = None

    if events_path.is_file():
        source = "events.jsonl"
        with events_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = ev.get("session_id") or ev.get("routing_key")
                wid = ev.get("worker_url") or ev.get("worker")
                if not sid or not wid:
                    continue
                sid_s, wid_s = str(sid), str(wid)
                if sid_s in last_worker:
                    pairs += 1
                    if last_worker[sid_s] != wid_s:
                        switches += 1
                last_worker[sid_s] = wid_s

    if pairs == 0 and router_log.is_file() and lifecycle_path.is_file():
        source = "router.log+lifecycle.jsonl"
        clean_log = ANSI_RE.sub("", router_log.read_text(encoding="utf-8", errors="ignore"))
        routes = dict(ROUTER_ROUTE_RE.findall(clean_log))
        if routes:
            last_worker.clear()
            with lifecycle_path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("kind") != "dispatch":
                        continue
                    ctx = ev.get("context") or {}
                    rid = ctx.get("request_id") or ev.get("request_id")
                    sid = ctx.get("session_id") or ev.get("session_id") or ev.get("tree_key")
                    if not rid or not sid or str(rid) not in routes:
                        continue
                    sid_s = str(sid)
                    wid_s = routes[str(rid)]
                    if sid_s in last_worker:
                        pairs += 1
                        if last_worker[sid_s] != wid_s:
                            switches += 1
                    last_worker[sid_s] = wid_s

    return {
        "worker_switch_source": source if pairs > 0 else None,
        "consecutive_pairs": pairs,
        "worker_switches": switches,
        "worker_switch_rate": round(switches / pairs, 4) if pairs > 0 else None,
    }


def parse_run(run_dir: Path, duration: float | None, stabilize: float) -> dict[str, Any]:
    launch_path = run_dir / "launch.json"
    manifest_path = run_dir / "run_manifest.json"
    aiperf_profile = run_dir / "agentx" / "profile_export.jsonl"
    rl_requests = run_dir / "rl_requests.jsonl"
    rl_steps = run_dir / "rl_steps.jsonl"
    telemetry_path = run_dir / "telemetry.jsonl"
    lifecycle_path = run_dir / "lifecycle.jsonl"

    meta: dict[str, Any] = {}
    if launch_path.is_file():
        meta = json.loads(launch_path.read_text(encoding="utf-8"))
    elif manifest_path.is_file():
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))

    warnings: list[str] = []
    if aiperf_profile.is_file():
        start_ns, stop_ns = parse_aiperf_window(lifecycle_path, duration, stabilize)
        if not lifecycle_path.is_file() or lifecycle_path.stat().st_size == 0:
            warnings.append("lifecycle.jsonl is missing or empty; steady-state window slicing and switch rate skipped")
        elif duration is not None and start_ns is None:
            warnings.append("lifecycle.jsonl has no 'phase_start' event for profiling phase")
        perf = parse_aiperf_profile(aiperf_profile, start_ns, stop_ns)
    elif rl_requests.is_file():
        perf = parse_rl_requests(rl_requests, rl_steps)
        start_ns, stop_ns = perf["window_unix_ns"]
    else:
        raise FileNotFoundError(f"No recognized export (agentx/profile_export.jsonl or rl_requests.jsonl) in {run_dir}")

    telemetry = parse_telemetry(telemetry_path, start_ns, stop_ns)
    if telemetry.get("available"):
        telemetry.update(parse_worker_switch_rate(run_dir))
    discard_audit = parse_bucket_discard_logs(run_dir)
    control_audit = parse_lifecycle_control_audit(lifecycle_path)

    proc_r = telemetry.get("process_io_read_bytes") or 0
    blk_r = telemetry.get("block_device_read_bytes")
    blk_ratio = telemetry.get("block_device_read_ratio")
    physical_nvme_verified = bool(
        (blk_ratio is not None and blk_ratio >= 0.85)
        or (discard_audit["entries"] > 0 and discard_audit["failures"] == 0 and (blk_ratio is None or blk_ratio >= 0.85))
    )

    eviction_policy = (meta.get("mooncake_environment") or {}).get("MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY")
    if eviction_policy == "none":
        warnings.append("MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY is 'none' (expected bounded fifo/lru)")
    if aiperf_profile.is_file() and discard_audit["entries"] == 0 and not (blk_ratio is not None and blk_ratio >= 0.85):
        warnings.append("No TOKENCAKE_BUCKET_DISCARD proof found and block_device_read_ratio < 0.85; verify preadv + POSIX_FADV_DONTNEED")
    if discard_audit["failures"] > 0:
        warnings.append(f"TOKENCAKE_BUCKET_DISCARD reported {discard_audit['failures']} fadvise failures")
    if control_audit["control_non_2xx"] > 0:
        warnings.append(
            f"lifecycle.jsonl recorded {control_audit['control_non_2xx']}/{control_audit['control_total']} "
            f"non-2xx control responses ({control_audit['control_status_counts']})"
        )
    if control_audit["control_errors"] > 0:
        warnings.append(f"lifecycle.jsonl recorded {control_audit['control_errors']} control_error events")
    if control_audit["cleanup_errors"] > 0:
        warnings.append(f"lifecycle.jsonl recorded {control_audit['cleanup_errors']} cleanup_error events")
    if proc_r > (100 << 20) and blk_r is not None and (blk_ratio is None or blk_ratio < 0.85):
        warnings.append(
            f"block_device_read_bytes ({blk_r:.0f}) / process_io_read_bytes ({proc_r:.0f}) = "
            f"{(blk_ratio or 0.0):.2%} < 85%; check whether fuse2fs or OS page cache bypassed physical NVMe reads"
        )

    provenance = {
        "run_dir": str(run_dir),
        "launch_or_manifest_sha256": sha256_file(launch_path) or sha256_file(manifest_path),
        "requests_sha256": sha256_file(aiperf_profile) or sha256_file(rl_requests),
        "rl_steps_sha256": sha256_file(rl_steps),
        "telemetry_sha256": sha256_file(telemetry_path),
        "lifecycle_sha256": sha256_file(lifecycle_path),
        "git_commit": meta.get("git_commit") or meta.get("source"),
        "eviction_policy": eviction_policy,
    }

    return {
        "schema_version": 1,
        "performance": perf,
        "storage_and_engine": telemetry,
        "fairness_audit": {
            "eviction_policy": eviction_policy,
            "physical_nvme_verified": physical_nvme_verified,
            "block_device_read_ratio": blk_ratio,
            "bucket_discard": discard_audit,
            "control_audit": control_audit,
            "warnings": warnings,
        },
        "provenance": provenance,
    }


def write_csv_row(report: dict[str, Any], csv_path: Path, label: str) -> None:
    p = report["performance"]
    s = report["storage_and_engine"]
    rl = p.get("rl_rollout") or {}
    row = {
        "label": label,
        "source": p["source"],
        "requests_per_s": p["requests_per_s"],
        "prompt_tokens_per_s": p["prompt_tokens_per_s"],
        "output_tokens_per_s": p["output_tokens_per_s"],
        "total_tokens_per_s": p["total_tokens_per_s"],
        "ttft_mean_ms": p["ttft_ms"]["mean"],
        "ttft_p50_ms": p["ttft_ms"]["p50"],
        "ttft_p95_ms": p["ttft_ms"]["p95"],
        "ttft_p99_ms": p["ttft_ms"]["p99"],
        "e2e_mean_ms": p["e2e_ms"]["mean"],
        "e2e_p50_ms": p["e2e_ms"]["p50"],
        "e2e_p95_ms": p["e2e_ms"]["p95"],
        "e2e_p99_ms": p["e2e_ms"]["p99"],
        "tpot_mean_ms": p["tpot_ms"]["mean"],
        "tpot_p50_ms": p["tpot_ms"]["p50"],
        "tpot_p95_ms": p["tpot_ms"]["p95"],
        "tpot_p99_ms": p["tpot_ms"]["p99"],
        "itl_mean_ms": p["itl_ms"]["mean"],
        "itl_p50_ms": p["itl_ms"]["p50"],
        "itl_p95_ms": p["itl_ms"]["p95"],
        "itl_p99_ms": p["itl_ms"]["p99"],
        "linker_ssd_stall_s": s.get("linker_ssd_stall_s"),
        "dram_util_mean": (s.get("dram_utilization") or {}).get("mean"),
        "dram_util_peak": (s.get("dram_utilization") or {}).get("max"),
        "dram_evicted_tokens": s.get("dram_evicted_tokens"),
        "master_successful_evictions": s.get("master_successful_evictions"),
        "master_soft_pin_key_count_max": s.get("master_soft_pin_key_count_max"),
        "master_soft_pin_key_count_mean": s.get("master_soft_pin_key_count_mean"),
        "master_promotion_completed_bytes": s.get("master_promotion_completed_bytes"),
        "prefetched_tokens": s.get("prefetched_tokens"),
        "prefetch_deferred_tokens": s.get("prefetch_deferred_tokens"),
        "prefetch_unfulfilled_tokens": s.get("prefetch_unfulfilled_tokens"),
        "prefetch_hit_tokens": s.get("prefetch_hit_tokens"),
        "process_io_read_bytes": s.get("process_io_read_bytes"),
        "process_io_write_bytes": s.get("process_io_write_bytes"),
        "block_device_read_bytes": s.get("block_device_read_bytes"),
        "block_device_write_bytes": s.get("block_device_write_bytes"),
        "block_device_read_ratio": s.get("block_device_read_ratio"),
        "nvme_read_amp": s.get("nvme_read_amp"),
        "ssd_hit_share_of_l2_l3": s.get("ssd_hit_share_of_l2_l3"),
        "ssd_hit_share_net_inference": s.get("ssd_hit_share_net_inference"),
        "l1_cache_hit_ratio": s.get("l1_cache_hit_ratio"),
        "l2_cache_hit_ratio": s.get("l2_cache_hit_ratio"),
        "l3_cache_hit_ratio": s.get("l3_cache_hit_ratio"),
        "worker_load_skew_max_over_min": s.get("worker_load_skew_max_over_min"),
        "recompute_ratio": s.get("recompute_ratio"),
        "recompute_fallback_tokens": s.get("recompute_fallback_tokens"),
        "rl_step_time_mean_s": (rl.get("step_time_s") or {}).get("mean"),
        "eviction_policy": report["fairness_audit"]["eviction_policy"],
        "bucket_discard_failures": report["fairness_audit"]["bucket_discard"]["failures"],
        "fairness_warning_count": len(report["fairness_audit"]["warnings"]),
        "requests_sha256": report["provenance"]["requests_sha256"],
    }
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.is_file()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Benchmark run directory")
    parser.add_argument("--duration", type=float, default=None, help="AIPerf profiling duration (seconds)")
    parser.add_argument("--stabilize", type=float, default=0.0, help="Warmup/stabilization trim (seconds)")
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON report to path")
    parser.add_argument("--append-csv", type=Path, default=None, help="Append summary row to CSV")
    parser.add_argument("--label", default="", help="Optional run label for CSV row")
    args = parser.parse_args()

    report = parse_run(args.run_dir, args.duration, args.stabilize)
    text = json.dumps(report, indent=2) + "\n"
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.append_csv:
        write_csv_row(report, args.append_csv, args.label or args.run_dir.name)


if __name__ == "__main__":
    main()
