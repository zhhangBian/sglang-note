"""Compare AIPerf profile statistics and counters across a paired scrape window."""

import json
from decimal import Decimal

from protocol import verify_replay


def snapshots(path):
    values = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            series, value = line.rsplit(None, 1)
            values[series] = Decimal(value)
    return values


def increments(before, after, metric, match=""):
    keys = {
        k
        for k in before.keys() | after.keys()
        if k.partition("{")[0] == metric and match in k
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


def read_arm(path):
    launch = path / "launch.json"
    cfg = json.loads(launch.read_text()) if launch.exists() else {}
    profile = json.loads(
        (path / "profile/profile_export_aiperf.json").read_text(), parse_float=Decimal
    )
    if profile.get("was_cancelled"):
        raise ValueError(f"Cancelled profile: {path}")
    metrics = {}

    def profile_row(label, key, stat, unit):
        entry = profile.get(key, {})
        if entry and entry["unit"] != unit:
            raise ValueError(f"{path}: unexpected unit for {key}")
        metrics[label] = entry.get(stat)

    profile_row("Requests/s", "request_throughput", "avg", "requests/sec")
    profile_row("Output tokens/s", "output_token_throughput", "avg", "tokens/sec")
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
    metrics["Master DRAM hit volume (GiB)"] = mem_bytes / gib if mem_bytes is not None else None
    metrics["Master SSD hit volume (GiB)"] = ssd_bytes / gib if ssd_bytes is not None else None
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
    if not arms:
        raise ValueError(f"No orchestrated arms in {root}")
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
    s = format(value, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s
