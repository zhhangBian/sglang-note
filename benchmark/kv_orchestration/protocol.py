"""Local service commands, phase snapshots and process ownership for one replay arm."""

import json
import os
import secrets
import shlex
import shutil
import signal
import socket
import subprocess as sp
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
META, RPC, MASTER, ROUTE = range(28740, 28744)


def url(port):
    return f"http://127.0.0.1:{port}"


def engines(c):
    return {f"engine{i}": 28744 + i for i in range(c.num_workers)}


def kv_event_ports(index):
    publish = 28900 + 2 * index
    return publish, publish + 1


def dump(p, v):
    p.write_text(json.dumps(v, indent=2) + "\n")


def output(*cmd):
    return sp.check_output(cmd, text=True).strip()


def engine_command(c, port, pair, ssd, active, index):
    store = {
        "local_hostname": c.mooncake_local_host,
        "metadata_server": url(META) + "/metadata",
        "device_name": c.mooncake_device,
        "protocol": c.mooncake_protocol,
        "master_server_address": f"127.0.0.1:{RPC}",
        "global_segment_size": c.dram_gib_per_rank * c.tp_size << 30,
        "local_buffer_size": 256 << 20,
        "enable_ssd_prefetch": True,
        "enable_ssd_offload": True,
        "ssd_offload_path": str(ssd),
        "load_mode": "layer_wise",
        "prefetch_policy": "wait_complete",
    }
    env = {
        "CUDA_VISIBLE_DEVICES": ",".join(pair),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMP_NUM_THREADS": "4",
        "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": "bucket_storage_backend",
        "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES": str(16 << 30),
        "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE": str(c.ssd_gib_per_rank << 30),
        "MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES": str(c.ssd_gib_per_rank << 30),
        "MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS": "true",
        "MC_NUM_TCP_IO_THREADS": "16",
        "MC_TCP_LANES_PER_PEER": "16",
        "MC_TCP_ADMISSION_TIMEOUT_MS": "30000",
        "MC_TCP_STATUS_TIMEOUT_SEC": "120",
        "MC_TCP_PROGRESS_TIMEOUT_SEC": "120",
    }
    publish, replay = kv_event_ports(index)
    events = {
        "publisher": "zmq",
        "bind": True,
        "endpoint": f"tcp://127.0.0.1:{publish}",
        "replay_endpoint": f"tcp://127.0.0.1:{replay}",
    }
    engine = [
        c.python_bin,
        "-m",
        "sglang.launch_server",
        "--model-path",
        c.model_path,
        "--served-model-name",
        c.served_model_name,
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "--tp-size",
        c.tp_size,
        "--dtype",
        c.dtype,
        "--context-length",
        c.context_length,
        "--page-size",
        c.page_size,
        "--mem-fraction-static",
        c.mem_fraction_static,
        "--sampling-backend",
        c.sampling_backend,
        "--enable-metrics",
        "--enable-cache-report",
        "--kv-events-config",
        json.dumps(events),
        "--enable-session-radix-cache",
        "--enable-unified-cache-external-linker",
        "--unified-cache-external-linker-backend",
        "mooncake",
        "--unified-cache-external-linker-config",
        json.dumps(store),
    ]
    if c.sglang_dir:
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(Path(c.sglang_dir) / "python"), os.getenv("PYTHONPATH")])
        )
    if c.trust_remote_code:
        engine.append("--trust-remote-code")
    if c.json_model_override_args:
        engine += ["--json-model-override-args", c.json_model_override_args]
    if c.attention_backend:
        engine += ["--attention-backend", c.attention_backend]
    if active:
        control = {
            "namespace": c.served_model_name,
            "engine_id": f"worker-{index}",
            "max_pinned_gpu_ratio": c.max_pinned_gpu_ratio,
        }
        if c.kv_control_cache_limits:
            control["cache_limits"] = json.loads(c.kv_control_cache_limits)
        engine += ["--kv-control-config", json.dumps(control)]
    return engine + shlex.split(c.extra_engine_args), env


def commands(c, run, ssd, pair, active, sock):
    urls = list(map(url, engines(c).values()))
    router = [
        c.router_bin,
        "--host",
        "127.0.0.1",
        "--port",
        ROUTE,
        "--model-id",
        c.served_model_name,
        "--tokenizer-path",
        Path(c.model_path) / "tokenizer.json",
        "--worker-urls",
        *urls,
        "--chat-routing",
        "legacy",
        "--policy",
        "cache_aware",
        "--request-timeout-secs",
        c.request_timeout_s,
        "--stream-idle-timeout-secs",
        c.request_timeout_s,
        "--stale-request-timeout-secs",
        2 * c.request_timeout_s,
    ]
    config = run / "router.json"
    if active:
        router += ["--kv-orchestration-config", config]
    mode = c.actions if active else "none"
    mode = {"queue_prefetch": "none", "both_prefetch": "prefetch"}.get(mode, mode)
    observer = [
        c.client_python,
        ROOT / "agentx_lifecycle.py",
        "--mode",
        mode,
        "--journal",
        run / "events.jsonl",
        "--socket",
        sock,
        "--config",
        config,
        "--router",
        url(ROUTE),
    ]
    client = [
        c.aiperf_bin,
        "profile",
        "--scenario",
        "inferencex-agentx-mvp",
        "--unsafe-override",
        "--custom-dataset-type",
        "weka_trace",
        "--input-file",
        Path(c.dataset_dir) / "weka"
        if (Path(c.dataset_dir) / "weka").is_dir()
        else Path(c.dataset_dir),
        "--url",
        url(ROUTE),
        "--model",
        c.served_model_name,
        "--tokenizer",
        c.model_path,
        "--max-context-length",
        c.context_length,
        "--endpoint-type",
        "chat",
        "--use-server-token-count",
        "--streaming",
        "--extra-inputs",
        "ignore_eos:true",
        "--concurrency",
        c.concurrency,
        "--cache-bust",
        "first_turn_prefix",
        "--session-header",
        "x-sgl-routing-key",
        "--trajectory-start-min-ratio",
        0,
        "--trajectory-start-max-ratio",
        0,
        "--burst-phase-starts",
        "--system-idle-gap-cap-seconds",
        10,
        "--random-seed",
        20261115,
        "--benchmark-duration",
        c.duration_s,
        "--benchmark-grace-period",
        c.request_timeout_s,
        "--request-timeout-seconds",
        c.request_timeout_s,
        "--agentic-warmup-grace-period",
        c.request_timeout_s,
        "--output-artifact-dir",
        run / "profile",
        "--no-gpu-telemetry",
        "--ui",
        "simple",
    ]
    if c.trust_remote_code:
        client.append("--tokenizer-trust-remote-code")
    axenv = {
        "PATH": str(Path(c.aiperf_bin).parent) + os.pathsep + os.environ["PATH"],
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(run.parent / "overlay"), os.getenv("PYTHONPATH")])
        ),
        "AGENTX_BUDGETS": str(run.parent / "budgets.json"),
        "AGENTX_ROUTER": url(ROUTE),
        "TOKENCAKE_AGENTX_EVENTS": str(sock),
        "TOKENCAKE_AGENTX_ACTIONS": mode,
        "TOKENCAKE_AGENTX_CONTROL": str(config),
        "AIPERF_DATASET_MMAP_BASE_PATH": str(run / "mmap"),
        "AIPERF_DATASET_MMAP_CACHE_DIR": str(run / "mmap/cache"),
        "AIPERF_RECORD_PROGRESS_STALL_TIMEOUT": str(c.request_timeout_s),
    }
    master = [
        c.master_bin,
        "--rpc_address=127.0.0.1",
        f"--rpc_port={RPC}",
        "--metrics_host=127.0.0.1",
        f"--metrics_port={MASTER}",
        "--enable_offload=true",
        "--offload_on_evict=false",
        "--promotion_on_hit=false",
        f"--eviction_high_watermark_ratio={c.eviction_watermark}",
        "--eviction_ratio=0.05",
        "--default_kv_lease_ttl=1000",
        "--logtostderr=true",
    ]
    specs = {
        "metadata": (
            [
                c.python_bin,
                "-m",
                "mooncake.http_metadata_server",
                "--host",
                "127.0.0.1",
                "--port",
                META,
            ],
            {},
        ),
        "master": (master, {}),
        "router": (router, {}),
        "observer": (observer, {}),
        "aiperf": (client, axenv),
    }
    for i, (name, port) in enumerate(engines(c).items()):
        devices = pair[i * c.tp_size : (i + 1) * c.tp_size]
        specs[name] = engine_command(c, port, devices, ssd / name, active, i)
    return {k: (list(map(str, v)), e) for k, (v, e) in specs.items()}


def empty_ports(c):
    event_ports = [
        port for index in range(c.num_workers) for port in kv_event_ports(index)
    ]
    for port in (META, RPC, MASTER, ROUTE, *engines(c).values(), *event_ports):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))


def fetch(port, path):
    with urllib.request.urlopen(url(port) + path, timeout=3) as r:
        return r.read()


def wait(p, test, seconds):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if p.poll() is not None:
            raise RuntimeError(f"Exited before ready: {p.args[0]} ({p.returncode})")
        try:
            if test():
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.3)
    raise TimeoutError(str(p.args[0]))


def ports_ready(port):
    with socket.create_connection(("127.0.0.1", port), timeout=1):
        return True


def snapshot(c, run, name):
    for p, label in [
        *((port, label) for label, port in engines(c).items()),
        (MASTER, "master"),
        (ROUTE, "router"),
    ]:
        (run / f"{name}-{label}.prom").write_bytes(fetch(p, "/metrics"))
    return time.time_ns()


def group_signal(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def tagged(run):
    # Children that established their own process group still inherit this arm tag.
    tag = os.fsencode(f"AGENTX_ARM_OWNER={run}")
    found = []
    for path in Path("/proc").glob("[0-9]*/environ"):
        try:
            if path.stat().st_uid == os.getuid() and tag in path.read_bytes().split(
                b"\0"
            ):
                found.append(int(path.parent.name))
        except (OSError, PermissionError):
            pass
    return found


def verify_replay(run):
    """Check that the nonblocking observation socket did not lose requests."""
    sent, done, exported = set(), set(), set()
    profiling = set()
    phases, drains = [], []
    with (run / "events.jsonl").open() as stream:
        for line in stream:
            e = json.loads(line)
            kind = e["kind"]
            if kind in ("cleanup_error", "completion_without_dispatch"):
                raise ValueError(f"{run.name}: lifecycle error: {kind}")
            if kind in ("dispatch", "completion"):
                rid = e["context"]["request_id"]
                seen = sent if kind == "dispatch" else done
                if rid in seen:
                    raise ValueError(f"{run}: duplicate {kind} {rid}")
                seen.add(rid)
                if kind == "dispatch" and e["phase"] == "profiling":
                    profiling.add(rid)
            elif kind.startswith("phase_") and e["phase"] == "profiling":
                if e["cancelled"] or e["drain_timed_out"]:
                    raise ValueError(
                        f"{run.name}: profiling cancelled or drain timed out"
                    )
                phases.append(kind)
            elif kind == "drained":
                drains.append(not e["timed_out"] and not e["unacknowledged"])
    with (run / "profile/profile_export.jsonl").open() as stream:
        for line in stream:
            meta = json.loads(line)["metadata"]
            if meta["phase_kind"] == "profiling":
                rid = meta["x_request_id"]
                if rid in exported:
                    raise ValueError(f"{run}: duplicate export {rid}")
                exported.add(rid)
    if (
        not profiling
        or profiling != exported
        or sent != done
        or drains != [True]
        or phases != ["phase_start", "phase_send_complete", "phase_complete"]
    ):
        raise ValueError(f"{run.name}: incomplete lifecycle journal or profile export")


def arm_settings(c, name):
    if name == "baseline":
        return {"actions": "none"}
    return {
        "actions": c.actions,
        "cache_limits": json.loads(c.kv_control_cache_limits),
        "max_pinned_gpu_ratio": c.max_pinned_gpu_ratio,
    }


def arm(c, run, ssd, pair, ordinals, sock):
    active = run.name.startswith("orchestrated")
    empty_ports(c)
    run.mkdir()
    jobs = {}
    spec = commands(c, run, ssd, ordinals, active, sock)
    dump(
        run / "launch.json",
        {
            **arm_settings(c, run.name),
            "commands": spec,
            "gpus": pair,
            "duration": c.duration_s,
            "warmup": c.warmup_s,
            "concurrency": c.concurrency,
        },
    )
    if active:
        dump(
            run / "router.json",
            {
                "caller_id": "agentx",
                "control_bearer": secrets.token_hex(24),
                "queue_capacity": 512,
                "max_operations": 4096,
                "max_workers": c.num_workers,
                "max_engine_bytes": 2097152,
                "rpc_timeout_ms": 20000,
                "poll_ms": 50,
                "operation_ttl_ms": 600000,
                "limits": {
                    "max_sessions": 2048,
                    "max_branches": 4096,
                    "max_requests": 8192,
                    "max_token_material_bytes": 536870912,
                    "max_claims": 2048,
                    "max_intents": 4096,
                    "max_identifier_bytes": 128,
                    "max_components": 4,
                },
            },
        )

    def launch(name):
        argv, extra = spec[name]
        with (run / f"{name}.log").open("x") as f:
            p = sp.Popen(
                argv,
                cwd=run,
                env=os.environ
                | {
                    "CUDA_VISIBLE_DEVICES": "",
                    "HF_HUB_OFFLINE": "1",
                    "AGENTX_ARM_OWNER": str(run),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONUNBUFFERED": "1",
                }
                | extra,
                start_new_session=True,
                stdout=f,
                stderr=sp.STDOUT,
            )
        jobs[name] = p
        dump(run / "pids.json", {k: v.pid for k, v in jobs.items()})
        return p

    ssd.mkdir()
    try:
        wait(launch("metadata"), lambda: ports_ready(META), 30)
        wait(launch("master"), lambda: fetch(MASTER, "/metrics"), 45)
        for name, port in engines(c).items():
            wait(
                launch(name), lambda port=port: fetch(port, "/health") is not None, 1800
            )
        wait(launch("router"), lambda: fetch(ROUTE, "/readyz") is not None, 180)

        def registered():
            data = fetch(MASTER, "/metrics").decode()
            ranks = [
                float(line.split()[-1])
                for line in data.splitlines()
                if line.startswith("segment_total_capacity_bytes{")
            ]
            if (
                len(ranks) != c.num_workers * c.tp_size
                or any(v != c.dram_gib_per_rank << 30 for v in ranks)
                or not all(
                    sum(p.is_dir() for p in (ssd / name).glob("rank_*")) == c.tp_size
                    for name in engines(c)
                )
            ):
                return False
            (run / "registered-master.prom").write_text(data)
            return True

        wait(jobs["master"], registered, 60)
        if active:
            workers = {
                name: json.loads(fetch(port, "/v1/kv/capabilities"))["data"]
                for name, port in engines(c).items()
            }
            dump(run / "capabilities.json", workers)
            caps = workers["engine0"]["public_protocol"]
            if any(w["public_protocol"] != caps for w in workers.values()):
                raise RuntimeError("Worker capabilities differ")
            if caps["paths"]["sglang.prefetch"][0] != ["storage_ssd", "storage_dram"]:
                raise RuntimeError(f"Unexpected default prefetch path: {caps}")
            req = urllib.request.Request(
                url(ROUTE) + "/v1/kv/capabilities",
                headers={
                    "Authorization": "Bearer "
                    + json.loads((run / "router.json").read_bytes())["control_bearer"]
                },
            )

            def discovered():
                with urllib.request.urlopen(req, timeout=3) as r:
                    return {
                        o["engine_id"]
                        for o in json.load(r)["data"]["owners"]
                        if o.get("public_protocol") == caps
                    } == {w["engine_id"] for w in workers.values()}

            wait(jobs["router"], discovered, 30)
        for name in engines(c):
            if "Setup Custom allreduce failed" in (run / f"{name}.log").read_text(
                errors="replace"
            ):
                raise RuntimeError(f"{name}: custom all-reduce initialization failed")
        wait(launch("observer"), sock.is_socket, 20)
        client = launch("aiperf")
        start = None
        marks = {}
        deadline = time.monotonic() + c.duration_s + 3 * c.request_timeout_s
        with (run / "events.jsonl").open() as journal:
            while client.poll() is None:
                while True:
                    position = journal.tell()
                    line = journal.readline()
                    if not line.endswith("\n"):
                        journal.seek(position)
                        break
                    ev = json.loads(line)
                    if ev["kind"] == "phase_start" and ev["phase"] == "profiling":
                        start = ev["unix_ns"]
                if start:
                    for label, sec in [("start", c.warmup_s), ("stop", c.duration_s)]:
                        if label not in marks and time.time_ns() >= start + sec * 10**9:
                            marks[label] = snapshot(c, run, label)
                if any(p.poll() is not None for k, p in jobs.items() if k != "aiperf"):
                    raise RuntimeError("Service exited during replay")
                if time.monotonic() > deadline:
                    raise TimeoutError("Replay deadline")
                time.sleep(0.2)
        if client.returncode or set(marks) != {"start", "stop"}:
            raise RuntimeError(
                f"Incomplete AIPerf run: exit={client.returncode}, snapshots={marks}"
            )
        dump(run / "counter-times.json", marks)
        jobs["observer"].terminate()
        if jobs["observer"].wait(timeout=180):
            raise RuntimeError("Observer did not drain")
        verify_replay(run)
        if active and c.actions in ("pin", "pin_prefetch"):
            # Read once after drain to keep measurement RPCs out of the window.
            protection = {}
            for name, port in engines(c).items():
                ctx = {
                    k: workers[name][k]
                    for k in ("engine_id", "engine_epoch", "namespace")
                }
                ctx["caller_id"] = "agentx"
                body = {"kind": "capacity", "context": ctx}
                req = urllib.request.Request(
                    url(port) + "/v1/kv/control",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=10) as r:
                        protection[name] = json.load(r)["data"]["protection"]
                except (OSError, ValueError, KeyError) as error:
                    print(
                        f"Missing protection counters for {name}: {error}", flush=True
                    )
            dump(run / "protection.json", protection)
    finally:
        for p in reversed(list(jobs.values())):
            group_signal(p.pid, signal.SIGTERM)
        for p in jobs.values():
            try:
                p.wait(timeout=8)
            except sp.TimeoutExpired:
                pass
        for p in jobs.values():
            group_signal(p.pid, signal.SIGKILL)
            p.wait()
        for pid in tagged(run):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        until = time.monotonic() + 5
        while tagged(run) and time.monotonic() < until:
            time.sleep(0.1)
        alive = [
            line
            for line in output("ps", "-eo", "pid=,pgid=,stat=").splitlines()
            if int(line.split()[1]) in {p.pid for p in jobs.values()}
            and not line.split()[2].startswith("Z")
        ]
        alive.extend(f"tagged pid {pid}" for pid in tagged(run))
        spills = [p.stat().st_size for p in ssd.rglob("*") if p.is_file()]
        if not alive:
            shutil.rmtree(ssd)
        try:
            empty_ports(c)
            ports_ok = True
        except OSError:
            ports_ok = False
        audit = {
            "live_group_members": alive,
            "ports_released": ports_ok,
            "spill_files_before": len(spills),
            "spill_bytes_before": sum(spills),
            "ssd_removed": not ssd.exists(),
        }
        dump(run / "cleanup.json", audit)
        if alive or not ports_ok or ssd.exists():
            raise RuntimeError(f"Cleanup audit failed: {audit}")
    dump(run / "complete.json", arm_settings(c, run.name))
