#!/usr/bin/env python3
"""Unified benchmark runner for AgentX 128K and 256K-512K long-context replays.

Runs inside `with_ssd_cleanup.sh` (or cleans up its own ephemeral SSD pool on
exit via `ExitStack` unless `--keep-ssd` is explicitly passed) and emits run
directories directly consumable by `scripts/benchmark/parse_metrics.py`.

All machine paths, device IDs, and resource budgets are passed via CLI or env.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.request

from render_orchestrator_config import load_baselines, render_configs


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def allocate_ports(count: int) -> list[int]:
    sockets: list[socket.socket] = []
    ports: list[int] = []
    try:
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            sockets.append(s)
            ports.append(s.getsockname()[1])
    finally:
        for s in sockets:
            s.close()
    return ports


def read_block_device_io(dev: str) -> tuple[int | None, int | None]:
    stat_path = Path(f"/sys/class/block/{dev}/stat")
    if not stat_path.is_file():
        return None, None
    fields = stat_path.read_text(encoding="utf-8").split()
    if len(fields) < 7:
        return None, None
    return int(fields[2]) * 512, int(fields[6]) * 512


def read_process_group_io(pid: int) -> tuple[int, int]:
    """Sum read_bytes and write_bytes across a process group via /proc/<pid>/io."""
    r_total = 0
    w_total = 0
    try:
        pgid = os.getpgid(pid)
    except OSError:
        return 0, 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if os.getpgid(int(entry.name)) != pgid:
                continue
            io_text = (entry / "io").read_text(encoding="utf-8")
        except OSError:
            continue
        for line in io_text.splitlines():
            if line.startswith("read_bytes:"):
                r_total += int(line.split(":", 1)[1].strip())
            elif line.startswith("write_bytes:"):
                w_total += int(line.split(":", 1)[1].strip())
    return r_total, w_total


def http_get_text(port: int, path: str, timeout: float = 5.0) -> str:
    url = f"http://127.0.0.1:{port}{path}"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def wait_ready(proc: subprocess.Popen[Any], check_fn: Any, timeout_s: float, label: str) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{label} exited prematurely with code {proc.returncode}")
        try:
            check_fn()
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for {label} after {timeout_s}s: {last_err}")


def stop_proc_group(proc: subprocess.Popen[Any], label: str, timeout_s: float = 30.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10.0)


def check_gpus_idle(gpu_ids: list[str]) -> None:
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi not found on PATH")
    # Build index -> UUID mapping first (`index` is invalid in --query-compute-apps).
    gpu_map_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,gpu_uuid", "--format=csv,noheader"],
        text=True,
    )
    index_to_uuid: dict[str, str] = {}
    for line in gpu_map_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            index_to_uuid[parts[0]] = parts[1]
    requested_uuids = {index_to_uuid.get(g, g) for g in gpu_ids}

    apps_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
    )
    busy_uuids = {line.strip() for line in apps_out.splitlines() if line.strip()}
    overlap = requested_uuids.intersection(busy_uuids)
    if overlap:
        raise RuntimeError(f"Selected GPUs are currently busy: {sorted(overlap)}")


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    baselines_cfg = load_baselines(args.baselines)
    common = baselines_cfg["common"]
    if args.workload not in baselines_cfg["workloads"]:
        raise KeyError(f"Unknown workload '{args.workload}'. Valid: {sorted(baselines_cfg['workloads'])}")
    workload = baselines_cfg["workloads"][args.workload]
    context_length = args.context_length or int(workload["context_length"])
    served_model = args.served_model_name or workload["served_model_name"]

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if len(gpu_list) != args.tp * args.workers:
        raise ValueError(f"Expected {args.tp * args.workers} GPUs for {args.workers}xTP{args.tp}, got {len(gpu_list)}")
    if len(set(gpu_list)) != len(gpu_list):
        raise ValueError(f"Duplicate GPU IDs in --gpus: {gpu_list}")

    if args.eviction_policy == "none" and not args.unsafe_allow_unbounded_ssd:
        raise ValueError(
            "MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY='none' violates fairness rules. "
            "Use 'fifo' or 'lru' (or pass --unsafe-allow-unbounded-ssd for isolated probes only)."
        )

    ssd_dir = args.ssd_dir or (Path(os.environ["TOKENCAKE_SSD_TMP_DIR"]) if "TOKENCAKE_SSD_TMP_DIR" in os.environ else None)
    if ssd_dir is None:
        raise ValueError("Specify --ssd-dir or run under with_ssd_cleanup.sh (sets TOKENCAKE_SSD_TMP_DIR)")

    tmp_dir = args.tmp_dir or (Path(os.environ["TMPDIR"]) if "TMPDIR" in os.environ else args.out_dir / ".tmp")
    rpc_port, metrics_port, router_port, hint_port, *rest_ports = allocate_ports(4 + 3 * args.workers)
    worker_ports = rest_ports[: args.workers]
    kv_event_ports = [
        (rest_ports[args.workers + 2 * i], rest_ports[args.workers + 2 * i + 1])
        for i in range(args.workers)
    ]
    worker_urls = [f"http://127.0.0.1:{p}" for p in worker_ports]
    hint_endpoint = f"tcp://127.0.0.1:{hint_port}"

    rendered = render_configs(
        baselines_cfg=baselines_cfg,
        baseline_name=args.baseline,
        hint_endpoint=hint_endpoint,
        worker_urls=worker_urls,
        tenant=args.tenant,
        storage_pool=args.storage_pool,
        namespace=args.namespace or served_model,
        master_metrics_url=f"http://127.0.0.1:{metrics_port}/metrics",
        bytes_per_token=workload.get("bytes_per_token"),
        max_prefetch_bps=args.max_prefetch_bps,
        max_prefetch_concurrency=args.max_prefetch_concurrency,
        max_ttl_ms=args.max_ttl_ms,
    )

    # Shared Mooncake environment defaults (each worker overrides FILE_STORAGE_PATH to worker-{idx}).
    # Honor caller-provided environment overrides for TCP tuning.
    mooncake_env = {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4"),
        "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": "bucket_storage_backend",
        "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE": str(args.ssd_max_gb << 30),
        "MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES": str(args.ssd_max_gb << 30),
        "MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY": args.eviction_policy,
        "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES": str(args.ssd_buffer_gb << 30),
        "MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS": os.environ.get("MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS", "1"),
        "MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS": os.environ.get("MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS", "true"),
        "MOONCAKE_OFFLOAD_USE_URING": "true" if common.get("mooncake_use_uring") else "false",
        "MC_NUM_TCP_IO_THREADS": os.environ.get("MC_NUM_TCP_IO_THREADS", "16"),
        "MC_TCP_LANES_PER_PEER": os.environ.get("MC_TCP_LANES_PER_PEER", "16"),
        "MC_TCP_ADMISSION_TIMEOUT_MS": os.environ.get("MC_TCP_ADMISSION_TIMEOUT_MS", "60000"),
        "MC_TCP_STATUS_TIMEOUT_SEC": os.environ.get("MC_TCP_STATUS_TIMEOUT_SEC", "300"),
        "MC_TCP_PROGRESS_TIMEOUT_SEC": os.environ.get("MC_TCP_PROGRESS_TIMEOUT_SEC", "300"),
    }

    if args.page_cache_discard and not args.discard_so:
        raise ValueError("--page-cache-discard requires --discard-so PATH (or disable with --no-page-cache-discard)")

    master_cmd = [
        str(args.mooncake_master),
        "--rpc_address=127.0.0.1",
        f"--rpc_port={rpc_port}",
        "--metrics_host=127.0.0.1",
        f"--metrics_port={metrics_port}",
        "--enable_offload=true",
        "--offload_on_evict=false",
        "--promotion_on_hit=false",
        f"--default_kv_lease_ttl={args.kv_lease_ttl_s}s",
        f"--eviction_high_watermark_ratio={args.eviction_high_watermark}",
        f"--eviction_ratio={args.eviction_ratio}",
        f"--promotion_admission_threshold={args.promotion_admission_threshold}",
        f"--promotion_max_per_heartbeat={args.promotion_max_per_heartbeat}",
    ]

    # mooncake_store.py divides global_segment_size by tp_size -> scale by tp.
    global_segment_bytes = args.dram_gib_per_rank * args.tp << 30
    worker_cmds: list[dict[str, Any]] = []
    for idx, port in enumerate(worker_ports):
        sub_gpus = ",".join(gpu_list[idx * args.tp : (idx + 1) * args.tp])
        pub_port, replay_port = kv_event_ports[idx]
        worker_ssd = ssd_dir / f"worker-{idx}"
        receiver_path = args.out_dir / f"receiver-{idx}.json"
        kv_events_cfg = {
            "publisher": "zmq",
            "bind": True,
            "endpoint": f"tcp://127.0.0.1:{pub_port}",
            "replay_endpoint": f"tcp://127.0.0.1:{replay_port}",
        }
        store_cfg: dict[str, Any] = {
            "local_hostname": args.mooncake_local_host,
            "device_name": args.mooncake_device,
            "protocol": args.mooncake_protocol,
            "check_server": False,
            "master_server_address": f"127.0.0.1:{rpc_port}",
            "master_metrics_port": metrics_port,
            "metadata_server": "P2PHANDSHAKE",
            "global_segment_size": global_segment_bytes,
            "local_buffer_size": 256 << 20,
            "enable_ssd_offload": True,
            "ssd_offload_path": str(worker_ssd),
            "load_mode": "layer_wise",
            "prefetch_policy": common["hicache_storage_prefetch_policy"],
        }
        if idx < len(rendered["receiver_configs"]):
            store_cfg["session_hints"] = str(receiver_path)
        cmd = [
            str(args.engine_python), "-m", "sglang.launch_server",
            "--model-path", str(args.model_path),
            "--served-model-name", served_model,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--tp-size", str(args.tp),
            "--dtype", "bfloat16",
            "--attention-backend", args.attention_backend,
            "--sampling-backend", "pytorch",
            "--context-length", str(context_length),
            "--json-model-override-args", json.dumps(workload["rope_scaling"]),
            "--mem-fraction-static", str(args.mem_fraction_static),
            "--chunked-prefill-size", str(args.chunked_prefill_size),
            "--page-size", str(common["page_size"]),
            "--kv-events-config", json.dumps(kv_events_cfg),
            "--enable-session-radix-cache",
            "--enable-unified-cache-external-linker",
            "--unified-cache-external-linker-backend", common["hicache_storage_backend"],
            "--unified-cache-external-linker-config", json.dumps(store_cfg),
            "--enable-metrics",
            "--enable-cache-report",
        ]
        worker_cmds.append({"index": idx, "gpus": sub_gpus, "ssd_dir": str(worker_ssd), "cmd": cmd})

    orch_path = args.out_dir / "orchestrator.json"
    router_cmd = [
        str(args.router_bin),
        "--model-id", served_model,
        "--tokenizer-path", str(args.model_path / "tokenizer.json"),
        "--worker-urls", *worker_urls,
        "--policy", rendered["router_policy"],
        "--chat-routing", "legacy",
        "--host", "127.0.0.1",
        "--port", str(router_port),
        "--request-timeout-secs", str(args.wait_seconds),
        "--stream-idle-timeout-secs", str(args.wait_seconds),
        "--stale-request-timeout-secs", str(2 * args.wait_seconds),
    ]
    if rendered["orchestrator_config"] is not None:
        router_cmd.extend(["--kv-orchestration-config", str(orch_path)])

    weka_dir = args.pool_dir / "weka" if (args.pool_dir / "weka").is_dir() else args.pool_dir
    aiperf_cmd = [
        str(args.harness_python or args.engine_python), "-m", "aiperf", "profile",
        "--scenario", "inferencex-agentx-mvp", "--unsafe-override",
        "--custom-dataset-type", "weka_trace", "--input-file", str(weka_dir),
        "--url", f"http://127.0.0.1:{router_port}", "--model", served_model,
        "--tokenizer", str(args.model_path), "--max-context-length", str(context_length),
        "--endpoint-type", "chat", "--use-server-token-count", "--streaming",
        "--extra-inputs", "ignore_eos:true", "--concurrency", str(args.concurrency),
        "--cache-bust", "first_turn_prefix", "--session-header", "x-sgl-routing-key",
        "--trajectory-start-min-ratio", str(args.trajectory_start_min_ratio),
        "--trajectory-start-max-ratio", str(args.trajectory_start_max_ratio),
        "--burst-phase-starts",
        "--system-idle-gap-cap-seconds", str(args.idle_gap_cap_s),
        "--random-seed", str(args.seed),
        "--benchmark-duration", str(args.duration),
        "--benchmark-grace-period", str(args.wait_seconds),
        "--request-timeout-seconds", str(args.wait_seconds),
        "--agentic-warmup-grace-period", str(args.wait_seconds),
        "--output-artifact-dir", str(args.out_dir / "agentx"),
        "--no-gpu-telemetry",
        "--ui", "simple",
    ]

    default_lifecycle = Path(__file__).resolve().parents[2] / "benchmark" / "kv_orchestration" / "agentx_lifecycle.py"
    lifecycle_script = args.lifecycle_script or (default_lifecycle if default_lifecycle.is_file() else None)

    return {
        "schema_version": 2,
        "workload": args.workload,
        "baseline": args.baseline,
        "served_model": served_model,
        "context_length": context_length,
        "tp": args.tp,
        "workers": args.workers,
        "gpus": gpu_list,
        "dram_gib_per_rank": args.dram_gib_per_rank,
        "global_segment_bytes": global_segment_bytes,
        "concurrency": args.concurrency,
        "duration_s": args.duration,
        "stabilize_s": args.stabilize,
        "seed": args.seed,
        "marker_id": os.environ.get("TOKENCAKE_AGENTX_MARKER_ID", args.marker_id),
        "block_device": args.block_device,
        "ssd_dir": str(ssd_dir),
        "tmp_dir": str(tmp_dir),
        "page_cache_discard": bool(args.page_cache_discard),
        "cudart_so": str(args.cudart_so) if args.cudart_so else None,
        "discard_so": str(args.discard_so) if args.discard_so else None,
        "lifecycle_script": str(lifecycle_script) if lifecycle_script else None,
        "mooncake_environment": mooncake_env,
        "ports": {
            "rpc": rpc_port,
            "metrics": metrics_port,
            "router": router_port,
            "hint": hint_port,
            "workers": worker_ports,
            "kv_events": kv_event_ports,
        },
        "rendered_configs": rendered,
        "master_cmd": master_cmd,
        "worker_cmds": worker_cmds,
        "router_cmd": router_cmd,
        "aiperf_cmd": aiperf_cmd,
        "provenance": {
            "pool_dir": str(args.pool_dir),
            "pool_manifest_sha256": (
                sha256_file(args.pool_dir / "manifest.json")
                or sha256_file(args.pool_dir.parent / "manifest.json")
            ),
            "baselines_sha256": sha256_file(args.baselines),
            "router_bin_sha256": sha256_file(args.router_bin),
            "discard_so_sha256": sha256_file(args.discard_so) if args.discard_so else None,
        },
    }


def write_launch_files(out_dir: Path, plan: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = plan["rendered_configs"]
    if rendered["orchestrator_config"] is not None:
        (out_dir / "orchestrator.json").write_text(
            json.dumps(rendered["orchestrator_config"], indent=2) + "\n", encoding="utf-8"
        )
    for idx, rcfg in enumerate(rendered["receiver_configs"]):
        (out_dir / f"receiver-{idx}.json").write_text(
            json.dumps(rcfg, indent=2) + "\n", encoding="utf-8"
        )
    launch = {k: v for k, v in plan.items() if k != "rendered_configs"}
    launch["actions"] = rendered["actions"]
    launch["router_policy"] = rendered["router_policy"]
    (out_dir / "launch.json").write_text(json.dumps(launch, indent=2) + "\n", encoding="utf-8")


def map_lifecycle_mode(actions: str) -> str:
    """Map baseline action label to Dec 16 agentx_lifecycle.py --mode choices."""
    if actions in ("none", "pin", "prefetch", "pin_prefetch"):
        return actions
    if actions in ("all", "tier_static"):
        return "pin_prefetch"
    raise ValueError(f"Unsupported actions value for agentx_lifecycle.py: {actions!r}")


def _cleanup_ssd(ssd_dir: Path, keep_ssd: bool) -> None:
    if keep_ssd or not ssd_dir.exists():
        return
    shutil.rmtree(ssd_dir, ignore_errors=False)
    if ssd_dir.exists():
        raise RuntimeError(f"Failed to clean up ephemeral SSD dir: {ssd_dir}")


def run_live(args: argparse.Namespace, plan: dict[str, Any]) -> None:
    if not args.model_path.is_dir():
        raise FileNotFoundError(f"Model path not found: {args.model_path}")
    if not args.router_bin.is_file():
        raise FileNotFoundError(f"Router binary not found: {args.router_bin}")
    if not args.mooncake_master.is_file():
        raise FileNotFoundError(f"mooncake_master not found: {args.mooncake_master}")
    if args.page_cache_discard and (not args.discard_so or not args.discard_so.is_file()):
        raise FileNotFoundError(f"discard-bucket-pages.so not found: {args.discard_so}")
    check_gpus_idle(plan["gpus"])

    out_dir = args.out_dir
    ssd_dir = Path(plan["ssd_dir"])
    tmp_dir = Path(plan["tmp_dir"])
    mmap_dir = out_dir / "mmap"
    ssd_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    (mmap_dir / "cache").mkdir(parents=True, exist_ok=True)
    for item in plan["worker_cmds"]:
        Path(item["ssd_dir"]).mkdir(parents=True, exist_ok=True, mode=0o700)
    write_launch_files(out_dir, plan)

    # Process-scoped environments: NEVER attach discard-bucket-pages.so to sgl-router or master.
    common_env = dict(os.environ)
    common_env["TMPDIR"] = str(tmp_dir)
    common_env["HF_HUB_OFFLINE"] = "1"
    common_env["TRANSFORMERS_OFFLINE"] = "1"
    common_env["HF_DATASETS_OFFLINE"] = "1"
    common_env["PYTHONDONTWRITEBYTECODE"] = "1"

    master_env = dict(common_env)
    master_env.update(plan["mooncake_environment"])
    master_env["MOONCAKE_OFFLOAD_FILE_STORAGE_PATH"] = str(ssd_dir)
    if plan["cudart_so"]:
        master_env["LD_PRELOAD"] = plan["cudart_so"]
    else:
        master_env.pop("LD_PRELOAD", None)

    router_env = dict(common_env)
    router_env.pop("LD_PRELOAD", None)

    worker_preload = ":".join(
        p for p in (plan["cudart_so"], plan["discard_so"] if args.page_cache_discard else None) if p
    )

    ports = plan["ports"]
    with ExitStack() as stack:
        stack.callback(_cleanup_ssd, ssd_dir, args.keep_ssd)

        master_log = stack.enter_context((out_dir / "master.log").open("w", encoding="utf-8"))
        master = subprocess.Popen(plan["master_cmd"], env=master_env, stdout=master_log, stderr=master_log, start_new_session=True)
        stack.callback(stop_proc_group, master, "mooncake_master")
        wait_ready(master, lambda: http_get_text(ports["metrics"], "/metrics"), 60, "mooncake_master")

        workers: list[subprocess.Popen[Any]] = []
        for item in plan["worker_cmds"]:
            w_env = dict(common_env)
            w_env.update(plan["mooncake_environment"])
            w_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            w_env["CUDA_VISIBLE_DEVICES"] = item["gpus"]
            w_env["MOONCAKE_OFFLOAD_FILE_STORAGE_PATH"] = item["ssd_dir"]
            w_env["SGLANG_HOST_IP"] = "127.0.0.1"
            w_env["NCCL_SOCKET_IFNAME"] = "lo"
            w_env["GLOO_SOCKET_IFNAME"] = "lo"
            if args.page_cache_discard:
                w_env["TOKENCAKE_SSD_CACHE_DISCARD_ROOT"] = str(ssd_dir)
            if worker_preload:
                w_env["LD_PRELOAD"] = worker_preload
            if args.skip_sgl_kernel_version_check or os.environ.get("SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK") == "1":
                w_env["SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK"] = "1"
            if args.sglang_python_path:
                existing = w_env.get("PYTHONPATH", "")
                w_env["PYTHONPATH"] = f"{args.sglang_python_path}:{existing}" if existing else args.sglang_python_path
            idx = item["index"]
            w_log = stack.enter_context((out_dir / f"worker-{idx}.log").open("w", encoding="utf-8"))
            w_proc = subprocess.Popen(item["cmd"], env=w_env, stdout=w_log, stderr=w_log, start_new_session=True)
            stack.callback(stop_proc_group, w_proc, f"worker-{idx}")
            workers.append(w_proc)
        for idx, w_proc in enumerate(workers):
            wait_ready(w_proc, lambda p=ports["workers"][idx]: http_get_text(p, "/health"), 900, f"worker-{idx}")

        router_log = stack.enter_context((out_dir / "router.log").open("w", encoding="utf-8"))
        router = subprocess.Popen(plan["router_cmd"], env=router_env, stdout=router_log, stderr=router_log, start_new_session=True)
        stack.callback(stop_proc_group, router, "sgl-router")
        wait_ready(router, lambda: http_get_text(ports["router"], "/readyz"), 120, "sgl-router")

        if args.run_consistency_probe:
            probe_req = urllib.request.Request(
                f"http://127.0.0.1:{ports['router']}/v1/chat/completions",
                data=json.dumps({
                    "model": plan["served_model"],
                    "messages": [{"role": "user", "content": "Reply with the exact sum: 17 + 25 ="}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(probe_req, timeout=120) as resp:
                probe_body = json.loads(resp.read().decode("utf-8"))
            probe_text = ((probe_body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            (out_dir / "output_consistency.json").write_text(
                json.dumps({
                    "prompt": "Reply with the exact sum: 17 + 25 =",
                    "temperature": 0.0,
                    "response_text": probe_text,
                    "response_sha256": hashlib.sha256(probe_text.encode("utf-8")).hexdigest(),
                    "usage": probe_body.get("usage"),
                }, indent=2) + "\n",
                encoding="utf-8",
            )

        if args.skip_aiperf:
            return

        aiperf_env = dict(common_env)
        aiperf_env["TOKENCAKE_AGENTX_MARKER_ID"] = os.environ.get("TOKENCAKE_AGENTX_MARKER_ID", args.marker_id)
        aiperf_env["AIPERF_DATASET_MMAP_BASE_PATH"] = str(mmap_dir)
        aiperf_env["AIPERF_DATASET_MMAP_CACHE_DIR"] = str(mmap_dir / "cache")
        aiperf_env["AIPERF_RECORD_PROGRESS_STALL_TIMEOUT"] = str(args.wait_seconds)
        py_parts: list[str] = []
        if plan["lifecycle_script"]:
            # Prepend Dec 16 lifecycle dir ahead of harness-site so it shadows older copies.
            py_parts.append(str(Path(plan["lifecycle_script"]).parent))
        if args.harness_site:
            py_parts.append(str(args.harness_site))
        if py_parts:
            aiperf_env["PYTHONPATH"] = os.pathsep.join(py_parts)

        lifecycle_proc: subprocess.Popen[Any] | None = None
        if plan["lifecycle_script"]:
            sock_path = tmp_dir / f"ax-{os.getpid()}.sock"
            sock_path.unlink(missing_ok=True)
            stack.callback(lambda p=sock_path: p.unlink(missing_ok=True))
            lc_mode = map_lifecycle_mode(plan["rendered_configs"]["actions"])
            aiperf_env.update({
                "AGENTX_ROUTER": f"http://127.0.0.1:{ports['router']}",
                "TOKENCAKE_AGENTX_MARKER_ID": os.environ.get("TOKENCAKE_AGENTX_MARKER_ID", args.marker_id),
                "TOKENCAKE_AGENTX_EVENTS": str(sock_path),
                "TOKENCAKE_AGENTX_ACTIONS": lc_mode,
                "TOKENCAKE_AGENTX_CONTROL": str(out_dir / "orchestrator.json"),
            })
            lc_cmd = [
                str(args.harness_python or args.engine_python), "-B", plan["lifecycle_script"],
                "--socket", str(sock_path), "--mode", lc_mode,
                "--journal", str(out_dir / "lifecycle.jsonl"),
                "--router", f"http://127.0.0.1:{ports['router']}",
            ]
            if (out_dir / "orchestrator.json").is_file():
                lc_cmd.extend(["--config", str(out_dir / "orchestrator.json")])
            lc_log = stack.enter_context((out_dir / "lifecycle.log").open("w", encoding="utf-8"))
            lifecycle_proc = subprocess.Popen(lc_cmd, env=aiperf_env, stdout=lc_log, stderr=lc_log, start_new_session=True)
            stack.callback(stop_proc_group, lifecycle_proc, "agentx_lifecycle")
            wait_ready(
                lifecycle_proc,
                lambda sp=sock_path: (_ for _ in ()).throw(FileNotFoundError(sp)) if not sp.is_socket() else None,
                15,
                "agentx_lifecycle",
            )
            if lifecycle_proc.poll() is not None:
                raise RuntimeError(f"agentx_lifecycle exited prematurely with code {lifecycle_proc.returncode}")

        aiperf_log = stack.enter_context((out_dir / "agentx.log").open("w", encoding="utf-8"))
        telemetry_fp = stack.enter_context((out_dir / "telemetry.jsonl").open("w", encoding="utf-8"))
        job = subprocess.Popen(plan["aiperf_cmd"], env=aiperf_env, stdout=aiperf_log, stderr=aiperf_log, start_new_session=True)
        stack.callback(stop_proc_group, job, "aiperf")

        deadline = time.monotonic() + args.duration + 2 * args.wait_seconds + 300
        while job.poll() is None and time.monotonic() < deadline:
            row: dict[str, Any] = {"unix_ns": time.time_ns()}
            try:
                worker_stats = []
                io_r_sum = 0
                io_w_sum = 0
                for idx, w_proc in enumerate(workers):
                    r_b, w_b = read_process_group_io(w_proc.pid)
                    io_r_sum += r_b
                    io_w_sum += w_b
                    worker_stats.append({
                        "metrics": http_get_text(ports["workers"][idx], "/metrics"),
                        "disk_read_bytes": r_b,
                        "disk_write_bytes": w_b,
                    })
                blk_r, blk_w = read_block_device_io(args.block_device)
                row.update({
                    "worker_stats": worker_stats,
                    "engine_metrics": worker_stats[0]["metrics"],
                    "store_metrics": http_get_text(ports["metrics"], "/metrics"),
                    "engine_disk_read_bytes": io_r_sum,
                    "engine_disk_write_bytes": io_w_sum,
                })
                try:
                    row["router_metrics"] = http_get_text(ports["router"], "/metrics")
                except OSError:
                    pass
                if blk_r is not None:
                    row["block_device_read_bytes"] = blk_r
                if blk_w is not None:
                    row["block_device_write_bytes"] = blk_w
            except OSError as exc:
                row["error"] = str(exc)
            telemetry_fp.write(json.dumps(row) + "\n")
            telemetry_fp.flush()
            try:
                job.wait(timeout=args.telemetry_interval_s)
            except subprocess.TimeoutExpired:
                pass
        if job.poll() != 0:
            raise RuntimeError(f"AIPerf failed or timed out: rc={job.returncode}")
        profile_export = out_dir / "agentx" / "profile_export.jsonl"
        if not profile_export.is_file() or profile_export.stat().st_size == 0:
            raise RuntimeError(f"AIPerf exited 0 but produced missing/empty export: {profile_export}")

        # Snapshot Router orchestration capabilities/feedback before teardown.
        orch_file = out_dir / "orchestrator.json"
        if orch_file.is_file():
            try:
                bearer = json.loads(orch_file.read_text(encoding="utf-8")).get("control_bearer")
                headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
                for endpoint, fname in (
                    ("/v1/kv/capabilities", "capabilities_feedback.json"),
                    ("/v1/kv/cluster_feedback", "cluster_feedback.json"),
                ):
                    try:
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{ports['router']}{endpoint}",
                            headers=headers,
                            method="GET",
                        )
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            (out_dir / fname).write_text(resp.read().decode("utf-8", errors="replace"), encoding="utf-8")
                    except OSError:
                        pass
            except (OSError, json.JSONDecodeError):
                pass

    # Parse metrics after clean teardown (so worker destructor logs flush).
    parse_script = Path(__file__).resolve().parent / "parse_metrics.py"
    if parse_script.is_file() and (out_dir / "agentx" / "profile_export.jsonl").is_file():
        cmd = [
            sys.executable, str(parse_script), str(out_dir),
            "--duration", str(args.duration),
            "--stabilize", str(args.stabilize),
            "--out-json", str(out_dir / "parsed_metrics.json"),
        ]
        if args.append_csv:
            cmd.extend(["--append-csv", str(args.append_csv), "--label", args.label or out_dir.name])
        subprocess.check_call(cmd)
    (out_dir / "drained").touch(exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path, default=Path(__file__).resolve().parents[2] / "experiments/configs/baselines.json")
    parser.add_argument("--workload", required=True, help="Workload key in baselines.json")
    parser.add_argument("--baseline", required=True, help="Baseline key in baselines.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--pool-dir", type=Path, required=True)
    parser.add_argument("--router-bin", type=Path, required=True)
    parser.add_argument("--mooncake-master", type=Path, required=True)
    parser.add_argument("--engine-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--harness-python", type=Path, default=None)
    parser.add_argument("--harness-site", type=Path, default=None)
    parser.add_argument("--lifecycle-script", type=Path, default=None)
    parser.add_argument("--sglang-python-path", default=None)
    parser.add_argument("--skip-sgl-kernel-version-check", action="store_true", help="Export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 to workers")
    parser.add_argument("--cudart-so", type=Path, default=None)
    parser.add_argument("--discard-so", type=Path, default=None)
    parser.add_argument("--page-cache-discard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ssd-dir", type=Path, default=None, help="Defaults to $TOKENCAKE_SSD_TMP_DIR")
    parser.add_argument("--keep-ssd", action="store_true", help="Skip deleting ephemeral SSD dir on exit (debug only)")
    parser.add_argument("--tmp-dir", type=Path, default=None, help="Defaults to $TMPDIR")
    parser.add_argument("--block-device", default="md1")
    parser.add_argument("--gpus", required=True, help="Comma-separated GPU IDs (len == tp * workers)")
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--attention-backend", default="triton")
    parser.add_argument("--mem-fraction-static", type=float, default=0.8)
    parser.add_argument("--chunked-prefill-size", type=int, default=4096)
    parser.add_argument("--dram-gib-per-rank", type=int, default=8, help="Mooncake DRAM GiB per TP rank (global_segment_size = value * tp)")
    parser.add_argument("--mooncake-protocol", default="tcp")
    parser.add_argument("--mooncake-local-host", default="127.0.0.1")
    parser.add_argument("--mooncake-device", default="")
    parser.add_argument("--ssd-max-gb", type=int, default=224)
    parser.add_argument("--ssd-buffer-gb", type=int, default=16)
    parser.add_argument("--eviction-policy", choices=("fifo", "lru", "none"), default="fifo")
    parser.add_argument("--unsafe-allow-unbounded-ssd", action="store_true")
    parser.add_argument("--kv-lease-ttl-s", type=int, default=5)
    parser.add_argument("--eviction-high-watermark", type=float, default=0.25)
    parser.add_argument("--eviction-ratio", type=float, default=0.2)
    parser.add_argument("--promotion-admission-threshold", type=int, default=2)
    parser.add_argument("--promotion-max-per-heartbeat", type=int, default=1)
    parser.add_argument("--run-consistency-probe", action="store_true", help="Run greedy temp=0 consistency probe after warmup")
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--storage-pool", default="mooncake-shared")
    parser.add_argument("--namespace", default=None, help="Defaults to served model name")
    parser.add_argument("--max-prefetch-bps", type=int, default=None)
    parser.add_argument("--max-prefetch-concurrency", type=int, default=None)
    parser.add_argument("--max-ttl-ms", type=int, default=120000)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--duration", type=int, default=600)
    parser.add_argument("--stabilize", type=int, default=60)
    parser.add_argument("--wait-seconds", type=int, default=3600)
    parser.add_argument("--idle-gap-cap-s", type=int, default=10)
    parser.add_argument("--trajectory-start-min-ratio", type=float, default=0.0)
    parser.add_argument("--trajectory-start-max-ratio", type=float, default=0.0)
    parser.add_argument("--telemetry-interval-s", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--marker-id", default="linker-tp2-v1", help="Deterministic cache-bust marker ID (overridden by TOKENCAKE_AGENTX_MARKER_ID)")
    parser.add_argument("--append-csv", type=Path, default=None)
    parser.add_argument("--label", default="")
    parser.add_argument("--skip-aiperf", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Write launch plan & configs without starting processes")
    args = parser.parse_args()

    plan = build_plan(args)
    if args.dry_run:
        write_launch_files(args.out_dir, plan)
        print(json.dumps({
            "dry_run": True,
            "out_dir": str(args.out_dir),
            "workload": plan["workload"],
            "baseline": plan["baseline"],
            "eviction_policy": plan["mooncake_environment"]["MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY"],
            "page_cache_discard": plan["page_cache_discard"],
            "workers": plan["workers"],
            "tp": plan["tp"],
            "global_segment_bytes": plan["global_segment_bytes"],
            "has_orchestrator_config": plan["rendered_configs"]["orchestrator_config"] is not None,
            "receiver_config_count": len(plan["rendered_configs"]["receiver_configs"]),
        }, indent=2))
        return
    run_live(args, plan)


if __name__ == "__main__":
    main()
