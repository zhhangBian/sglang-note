"""Compare AIPerf profile statistics and counters across a paired scrape window."""

import json
import re
import statistics
from collections import defaultdict
from decimal import Decimal
from itertools import pairwise

from protocol import verify_replay


def snapshots(path):
    values = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            series, value = line.rsplit(None, 1)
            values[series] = Decimal(value)
    return values


def increments(before, after, metric, match=""):
    filters = (match,) if isinstance(match, str) else match
    keys = {
        k
        for k in before.keys() | after.keys()
        if k.partition("{")[0] == metric and all(f in k for f in filters)
    }
    if not keys:
        return None
    total = 0
    for key in keys:
        if key not in after or after[key] < before.get(key, 0):
            raise ValueError(f"Counter reset or missing series: {key}")
        total += after[key] - before.get(key, 0)
    return total


def ratio(a, b, scale=1):
    return scale * a / b if a is not None and b else None


def window_metrics(path, metrics):
    marks = json.loads((path / "counter-times.json").read_bytes())
    start, stop = marks["start"], marks["stop"]
    if stop <= start:
        raise ValueError(f"Invalid sample window: {path}")
    routes = dict(
        re.findall(
            r'request_id=(\S+) method=POST path=/v1/chat/completions.*?worker="http://127.0.0.1:(\d+)"',
            re.sub(
                r"\x1b\[[0-9;]*m", "", (path / "router.log").read_text(errors="replace")
            ),
        )
    )
    turns, pins, protected = {}, set(), set()
    with (path / "events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            if e["kind"] == "dispatch":
                ctx = e["context"]
                turns[ctx["request_id"]] = (ctx["session_id"], e["turn_idx"])
            if e["kind"] != "control":
                continue
            req = e["request"]
            key = req.get("message_id")
            if req.get("action") == "sglang.pin" and start <= e["observer_ns"] < stop:
                pins.add(key)
            for op in (e["reply"].get("data") or {}).get("operations", []):
                update = (op.get("result") or {}).get("update", {})
                if "protection_active" in update.get("completed_steps", []):
                    protected.add(key)
    metrics["PIN submissions"] = len(pins)
    metrics["PIN confirmed active at least once"] = len(pins & protected)
    sessions = defaultdict(list)
    latencies = []
    completed = errors = total_errors = 0
    with (path / "profile/profile_export.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            m = row["metadata"]
            if m["phase_kind"] != "profiling":
                continue
            rid, ts = m["x_request_id"], m["request_start_ns"]
            if row.get("error"):
                total_errors += 1
                errors += start <= ts < stop
                continue
            if rid in turns and rid in routes:
                session, turn = turns[rid]
                sessions[session].append((ts, turn, routes[rid]))
            completed += start <= m["request_end_ns"] < stop
            if start <= ts < stop:
                ttft = row["metrics"]["time_to_first_token"]
                if ttft["unit"] != "ms":
                    raise ValueError(f"Unexpected TTFT unit: {path}")
                latencies.append(ttft["value"])
    same = [
        u == v
        for items in sessions.values()
        for (_, a, u), (ts, b, v) in pairwise(sorted(items))
        if start <= ts < stop and b == a + 1
    ]
    metrics["Consecutive turns on same worker (%)"] = ratio(sum(same), len(same), 100)
    metrics["Window requests/s"] = completed * 1e9 / (stop - start)
    metrics["Window arrival errors"] = errors
    metrics["Request errors"] = total_errors
    metrics["Window TTFT samples"] = len(latencies)
    metrics["Window TTFT avg (ms)"] = statistics.mean(latencies) if latencies else None
    metrics["Window TTFT p50 (ms)"] = (
        statistics.median(latencies) if latencies else None
    )
    metrics["Window TTFT p95 (ms)"] = (
        statistics.quantiles(latencies, n=100, method="inclusive")[94]
        if len(latencies) > 1
        else None
    )


def read_arm(path):
    launch = path / "launch.json"
    cfg = json.loads(launch.read_text()) if launch.exists() else {}
    profile = json.loads(
        (path / "profile/profile_export_aiperf.json").read_text(), parse_float=Decimal
    )
    if profile.get("was_cancelled"):
        raise ValueError(f"Cancelled profile: {path}")
    metrics = {}
    window_metrics(path, metrics)

    def profile_row(label, key, stat, unit):
        entry = profile.get(key, {})
        if entry and entry["unit"] != unit:
            raise ValueError(f"{path}: unexpected unit for {key}")
        metrics[label] = entry.get(stat)

    profile_row(
        "AIPerf requests/s (incl. drain)", "request_throughput", "avg", "requests/sec"
    )
    profile_row("Output tokens/s", "output_token_throughput", "avg", "tokens/sec")
    if (profile.get("error_request_count") or {}).get("avg") is not None:
        profile_row("Request errors", "error_request_count", "avg", "requests")
    for stat in ("avg", "p50", "p95"):
        profile_row(f"TTFT {stat} (ms)", "time_to_first_token", stat, "ms")
    profile_row("TPOT p50 / AIPerf ITL (ms)", "inter_token_latency", "p50", "ms")
    for stat in ("avg", "p50", "p95"):
        profile_row(f"E2E {stat} (ms)", "request_latency", stat, "ms")
    profile_row(
        "AIPerf cached prompt tokens (%)",
        "overall_usage_prompt_cache_read_pct",
        "avg",
        "%",
    )
    labels = {p.stem.partition("-")[2] for p in path.glob("start-engine*.prom")}
    expected = {k for k in cfg.get("commands", {}) if k.startswith("engine")}
    if (
        not labels
        or (expected and labels != expected)
        or labels != {p.stem.partition("-")[2] for p in path.glob("stop-engine*.prom")}
    ):
        raise ValueError(f"Unpaired or missing engine snapshots: {path}")

    def pair(label):
        return tuple(
            snapshots(path / f"{when}-{label}.prom") for when in ("start", "stop")
        )

    engines = [pair(label) for label in labels]
    master = pair("master")

    def engine(key, match=""):
        vals = [increments(*p, "sglang:" + key, match) for p in engines]
        return sum(vals) if None not in vals else None

    router = pair("router")
    policy = "sgl_router_policy_decisions_total"
    total = increments(*router, policy, 'policy="cache_aware"')
    hits = increments(*router, policy, 'reason="cache_candidate"') or 0
    metrics["Router cache candidates (%)"] = ratio(hits, total, 100)
    metrics["GPU blocks stored (events)"] = increments(
        *router, "sgl_router_kv_events_total", 'event="block_stored",medium="GPU"'
    )
    for outcome in ("submitted", "shared"):
        metrics[f"Storage hints {outcome} (all ranks)"] = engine(
            "linker_storage_hints_total", f'outcome="{outcome}"'
        )
    for source in ("control", "queue"):
        for outcome in ("submitted", "shared"):
            metrics[f"{source} hints {outcome}"] = engine(
                "linker_storage_hints_total",
                (f'source="{source}"', f'outcome="{outcome}"'),
            )
        for stage in ("hinted", "loaded"):
            metrics[f"{source} payload {stage} (GiB)"] = ratio(
                engine(
                    "linker_hint_bytes_total",
                    (f'source="{source}"', f'stage="{stage}"'),
                ),
                1 << 30,
            )
    protection = path / "protection.json"
    counts = json.loads(protection.read_text()) if protection.exists() else {}
    for label, key in [
        ("PIN handoffs", "handoffs_total"),
        ("PIN handoff timeouts", "handoff_timeouts_total"),
    ]:
        metrics[f"{label} (incl. drain)"] = (
            sum(counts[k][key] for k in labels)
            if all(key in (counts.get(k) or {}) for k in labels)
            else None
        )
    metrics["Engine control POSTs"] = (
        engine("http_requests_total", 'endpoint="/v1/kv/control"') or 0
    )
    metrics["Input processing per worker (s, TP0)"] = ratio(
        engine(
            "scheduler_stage_seconds_total",
            ('category="process_input_requests"', 'tp_rank="0"'),
        ),
        len(engines),
    )
    metrics["Engine queue avg (ms, TP0)"] = ratio(
        engine("queue_time_seconds_sum", 'tp_rank="0"'),
        engine("queue_time_seconds_count", 'tp_rank="0"'),
        1000,
    )
    metrics["Engine queue <= 2 s, TP0 (%)"] = ratio(
        engine("queue_time_seconds_bucket", ('tp_rank="0"', 'le="2.0"')),
        engine("queue_time_seconds_count", 'tp_rank="0"'),
        100,
    )
    metrics["Prompt tokens"] = engine("prompt_tokens_histogram_sum")
    metrics["Generated tokens"] = engine("generation_tokens_histogram_sum")
    metrics["TPOT avg / engine (ms)"] = ratio(
        engine("request_time_per_output_token_seconds_sum"),
        engine("request_time_per_output_token_seconds_count"),
        1000,
    )
    for label, key in [
        ("Linker fwd_wait", "linker_forward_wait_seconds"),
        ("Linker offload", "linker_offload_duration_seconds"),
    ]:
        seconds = engine(key + "_sum")
        metrics[label + " (rank-seconds)"] = seconds
        metrics[label + " avg (s/event)"] = ratio(seconds, engine(key + "_count"))
    prompt = metrics["Prompt tokens"]
    metrics["Device cache hit rate (%)"] = ratio(
        engine("cached_tokens_total", 'cache_source="device"'), prompt, 100
    )
    uncached = engine("uncached_prompt_tokens_histogram_sum")
    metrics["Engine cached prompt tokens (%)"] = (
        ratio(prompt - uncached, prompt, 100)
        if None not in (prompt, uncached)
        else None
    )
    for label, key in [
        ("Master DRAM hits", "mem_cache_hit_nums_"),
        ("Master SSD hits", "file_cache_hit_nums_"),
        ("Master eviction events", "master_successful_evictions_total"),
        ("Master DRAM evicted keys", "master_evicted_key_count_mem"),
        ("Master evicted keys", "master_evicted_key_count"),
        (
            "Master SSD replica eviction requests",
            "master_evict_disk_replica_requests_total",
        ),
    ]:
        metrics[label] = increments(*master, key)
    mem_bytes = increments(*master, "mem_cache_hit_bytes_total")
    ssd_bytes = increments(*master, "file_cache_hit_bytes_total")
    gib = Decimal(1 << 30)
    metrics["Master promotion completed (GiB)"] = ratio(
        increments(*master, "master_promotion_completed_bytes_total"), gib
    )
    metrics["Master DRAM hit volume (GiB)"] = (
        mem_bytes / gib if mem_bytes is not None else None
    )
    metrics["Master SSD hit volume (GiB)"] = (
        ssd_bytes / gib if ssd_bytes is not None else None
    )
    metrics["Master SSD hit share (%)"] = (
        ratio(ssd_bytes, mem_bytes + ssd_bytes, 100)
        if None not in (mem_bytes, ssd_bytes)
        else None
    )
    if (path / "events.jsonl").exists():
        try:
            verify_replay(path)
        except (ValueError, OSError, KeyError) as error:
            cfg["journal_warning"] = str(error)
    return metrics, cfg


def compare(root):
    base, cfg = read_arm(root / "baseline")
    arms = sorted(p for p in root.glob("orchestrated*") if p.is_dir())
    share = base["Master SSD hit share (%)"]
    if share is not None and not 35 <= share <= 75:
        print(
            f"Baseline SSD hit share {share:.2f}% is outside the 35–75% target. "
            "Recalibrate and rerun all arms together for an SSD pressure comparison.\n"
        )
    if not arms:
        if cfg.get("journal_warning"):
            print(f"Journal check: {cfg['journal_warning']}.\n")
        print("| Metric | baseline |\n|---|---:|")
        for label, value in base.items():
            print(f"| {label} | {number(value)} |")
        return
    for path in arms:
        current, other = read_arm(path)
        windows = [
            f"{c['duration'] - c['warmup']} s"
            if "warmup" in c and "duration" in c
            else "unknown"
            for c in (cfg, other)
        ]
        window = windows[0] if windows[0] == windows[1] else " vs ".join(windows)
        print(f"\n**baseline vs {path.name}** · engine/master window: {window}\n")
        for settings in (cfg, other):
            if settings.get("journal_warning"):
                print(f"Journal check: {settings['journal_warning']}.\n")
        for key in ("duration", "warmup", "concurrency", "gpus"):
            if cfg.get(key) != other.get(key):
                print(
                    f"Comparison uses different {key}: {cfg.get(key)} vs {other.get(key)}.\n"
                )
        print(f"| Metric | baseline | {path.name} | Change |\n|---|---:|---:|---:|")
        for label, b in base.items():
            v = current[label]
            delta = "—"
            if None not in (v, b):
                if label.endswith("(%)"):
                    delta = f"{v - b:+.2f} pp"
                elif b:
                    delta = f"{100 * (v - b) / b:+.2f}%"
            print(f"| {label} | {number(b)} | {number(v)} | {delta} |")


def number(value):
    if value is None:
        return "—"
    s = format(value, ".6f")
    return s.rstrip("0").rstrip(".") if "." in s else s
