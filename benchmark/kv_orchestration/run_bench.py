"""Replay AgentX sessions against local SGLang workers and a shared Mooncake Master."""

import argparse
import fcntl
import hashlib
import ipaddress
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from protocol import ROOT, arm, arm_settings, commands, dump, verify_replay
from report import compare

DEFAULTS = {
    "model_path": "",
    "served_model_name": "",
    "dtype": "auto",
    "context_length": 131072,
    "page_size": 64,
    "mem_fraction_static": 0.8,
    "attention_backend": "",
    "sampling_backend": "pytorch",
    "json_model_override_args": "",
    "trust_remote_code": False,
    "extra_engine_args": "",
    "num_workers": 1,
    "tp_size": 2,
    "gpus": "",
    "dram_gib_per_rank": 48,
    "ssd_gib_per_rank": 160,
    "mooncake_protocol": "rdma",
    "mooncake_device": None,
    "mooncake_local_host": "",
    "ssd_dir": "/tmp/kv-linker-ssd",
    "eviction_watermark": 0.85,
    "max_pinned_gpu_ratio": 0.25,
    "kv_control_cache_limits": "",
    "dataset_dir": "",
    "concurrency": 32,
    "duration_s": 900,
    "request_timeout_s": 2400,
    "warmup_s": 180,
    "arms": "baseline,orchestrated",
    "actions": "pin_prefetch",
    "resume_run": "",
    "output_dir": "./runs",
    "sglang_dir": "",
    "router_bin": "sgl-router",
    "python_bin": sys.executable,
    "aiperf_bin": "",
    "master_bin": "mooncake_master",
}


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="JSON file of run options")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("dry-run", "print launch plans without starting services"),
        ("run", "launch services and replay sessions"),
    ]:
        p = sub.add_parser(name, help=help_text, argument_default=argparse.SUPPRESS)
        p.add_argument("--config", help="JSON file of run options")
        for key, default in DEFAULTS.items():
            flag = "--" + key.replace("_", "-")
            if isinstance(default, bool):
                p.add_argument(flag, action=argparse.BooleanOptionalAction)
            else:
                p.add_argument(
                    flag,
                    type=type(default) if default is not None else str,
                    help=f"default: {default!r}; env: {key.upper()}",
                )
    prep = sub.add_parser(
        "prepare-dataset",
        help="unpack Hugging Face AgentX traces.jsonl into a verified Weka pool",
    )
    prep.add_argument(
        "--source",
        type=Path,
        required=True,
        help="path to traces.jsonl or a downloaded HF dataset directory containing it",
    )
    prep.add_argument(
        "--output",
        type=Path,
        required=True,
        help="output pool directory (creates weka/*.json and manifest.json)",
    )
    prep.add_argument(
        "--max-context-length",
        type=int,
        default=0,
        help="optional max(in + out) token cap; 0 keeps all traces verbatim (default: 0)",
    )
    sub.add_parser("summarize", help="print a Markdown comparison").add_argument(
        "run_dir", type=Path
    )
    return parser.parse_args()


def local_host():
    # Route lookup selects the source IPv4 without sending a packet.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))
            candidates = [sock.getsockname()[0]]
        except OSError:
            candidates = []
    if not candidates or ipaddress.ip_address(candidates[0]).is_loopback:
        candidates.extend(socket.gethostbyname_ex(socket.gethostname())[2])
    for address in candidates:
        if not ipaddress.ip_address(address).is_loopback:
            return address
    raise ValueError("No non-loopback IPv4 found; set --mooncake-local-host")


def binary(value):
    resolved = shutil.which(value)
    return os.path.abspath(resolved or value) if resolved or "/" in value else value


def resolve(args):
    config = json.loads(Path(args.config).read_text()) if args.config else {}
    if not isinstance(config, dict) or set(config) - DEFAULTS.keys():
        raise ValueError("Config must be an object with known snake_case option names")
    values = {}
    for k, default in DEFAULTS.items():
        v = getattr(args, k, os.environ.get(k.upper(), config.get(k, default)))
        if (
            isinstance(default, str)
            and not isinstance(v, str)
            and k not in ("json_model_override_args", "kv_control_cache_limits")
        ):
            raise ValueError(f"{k} must be a string")
        if k in ("json_model_override_args", "kv_control_cache_limits") and v:
            obj = json.loads(v) if isinstance(v, str) else v
            if not isinstance(obj, dict):
                raise ValueError(f"{k} must be a JSON object")
            v = json.dumps(obj)
        elif isinstance(default, bool):
            v = {"true": True, "false": False, "1": True, "0": False}[str(v).lower()]
        elif isinstance(default, (int, float)):
            v = type(default)(v)
        values[k] = v
    c = argparse.Namespace(**values)
    if not c.model_path:
        raise ValueError("--model-path is required")
    if args.command == "run" and not c.dataset_dir:
        raise ValueError("--dataset-dir is required for run")
    c.served_model_name = c.served_model_name or Path(c.model_path).name
    c.model_path = str(Path(c.model_path).expanduser().resolve())
    c.dataset_dir = str(Path(c.dataset_dir or "agentx-pool").expanduser().resolve())
    repo_root = Path(__file__).resolve().parents[2]
    if not c.sglang_dir and (repo_root / "python/sglang").is_dir():
        c.sglang_dir = str(repo_root)
    if c.router_bin == "sgl-router" and c.sglang_dir:
        built_router = Path(c.sglang_dir) / "sgl-router/target/release/sgl-router"
        if built_router.is_file():
            c.router_bin = str(built_router)
    for k in ("output_dir", "ssd_dir", "sglang_dir", "resume_run"):
        if getattr(c, k):
            setattr(c, k, str(Path(getattr(c, k)).expanduser().resolve()))
    if (
        min(
            c.num_workers,
            c.tp_size,
            c.concurrency,
            c.page_size,
            c.context_length,
            c.request_timeout_s,
            c.dram_gib_per_rank,
            c.ssd_gib_per_rank,
        )
        < 1
        or not 0 <= c.warmup_s < c.duration_s
        or not 0 < c.mem_fraction_static <= 1
        or not 0 < c.eviction_watermark <= 1
        or not 0 <= c.max_pinned_gpu_ratio <= 1
    ):
        raise ValueError("Invalid topology, capacity, ratio or timing")
    if c.mooncake_protocol not in ("rdma", "tcp"):
        raise ValueError("--mooncake-protocol must be rdma or tcp")
    if c.mooncake_device is None:
        c.mooncake_device = "mlx5_0" if c.mooncake_protocol == "rdma" else ""
    c.mooncake_local_host = c.mooncake_local_host or (
        local_host() if c.mooncake_protocol == "rdma" else "127.0.0.1"
    )
    c.arms = [a.strip() for a in c.arms.split(",")]
    if len(set(c.arms)) != len(c.arms) or not all(
        re.fullmatch(r"baseline|orchestrated[\w.-]*", a) for a in c.arms
    ):
        raise ValueError("Use distinct baseline or orchestrated* arm names")
    if c.actions not in (
        "pin_prefetch",
        "pin",
        "prefetch",
        "none",
        "queue_prefetch",
        "both_prefetch",
    ):
        raise ValueError("Unknown lifecycle action mode")
    limits = json.loads(c.kv_control_cache_limits or "{}")
    if c.actions in ("pin", "pin_prefetch"):
        limits.setdefault("pin_handoff_timeout_s", 30)
    if c.actions not in ("pin_prefetch", "queue_prefetch", "both_prefetch"):
        if limits.get("prefetch_lookahead_requests"):
            raise ValueError("This action mode disables queue lookahead")
        limits["prefetch_lookahead_requests"] = 0
    elif c.actions in ("queue_prefetch", "both_prefetch") and not limits.get(
        "prefetch_lookahead_requests", 1
    ):
        raise ValueError(f"{c.actions} requires positive lookahead")
    c.kv_control_cache_limits = json.dumps(limits, sort_keys=True)
    c.python_bin = binary(c.python_bin)
    sibling = Path(c.python_bin).with_name("aiperf")
    c.aiperf_bin = binary(
        c.aiperf_bin or (str(sibling) if sibling.is_file() else "aiperf")
    )
    client_python = Path(c.aiperf_bin).with_name("python")
    c.client_python = (
        str(client_python)
        if client_python.is_absolute() and client_python.is_file()
        else c.python_bin
    )
    master_sibling = (
        Path(c.python_bin).with_name(c.master_bin) if "/" not in c.master_bin else None
    )
    if master_sibling and master_sibling.is_file():
        c.master_bin = str(master_sibling)
    c.router_bin, c.master_bin = map(binary, (c.router_bin, c.master_bin))
    return c


def gpu_inventory(query, fields):
    return subprocess.check_output(
        ["nvidia-smi", f"--query-{query}={fields}", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()


def devices(c, dry):
    n = c.num_workers * c.tp_size
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected = c.gpus or mask
    items = [v.strip() for v in selected.split(",")] if selected else []
    if not dry or (not items and mask is None and shutil.which("nvidia-smi")):
        rows = [
            list(map(str.strip, line.split(",")))
            for line in gpu_inventory("gpu", "index,uuid")
        ]
        aliases = {key: uuid for index, uuid in rows for key in (index, uuid)}
        allowed = (
            {aliases.get(v.strip()) for v in mask.split(",")}
            if mask is not None
            else set(aliases.values())
        )
        busy = set(gpu_inventory("compute-apps", "gpu_uuid")) if not dry else set()
        candidates = (
            [aliases.get(v) for v in items] if items else [uuid for _, uuid in rows]
        )
        available = [v for v in candidates if v and v in allowed and v not in busy]
        if c.gpus and len(available) != len(candidates):
            raise ValueError(
                "Requested GPU is occupied, unknown or outside CUDA_VISIBLE_DEVICES"
            )
        items = available
    elif not items and mask is None:
        items = list(map(str, range(n)))  # CPU-only command preview
    if not c.gpus:
        items = items[:n]
    if (
        len(items) != n
        or len(set(items)) != n
        or not all(re.fullmatch(r"[0-9]+|GPU-[\w-]+", v) for v in items)
    ):
        raise ValueError(f"Need {n} distinct GPU ordinals or UUIDs, got {items}")
    return items


def cuda_ordinals(c, pair):
    # Custom all-reduce requires ordinal masks. Verify the resulting mapping
    # against the UUIDs used for the idle check before launching any worker.
    inventory = [line.split(", ") for line in gpu_inventory("gpu", "pci.bus_id,uuid")]
    uuids = [uuid for _, uuid in sorted(inventory)]
    ids = [str(uuids.index(uuid)) for uuid in pair]
    probe = """import torch
for i in range(torch.cuda.device_count()):
    print("GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-"))
"""
    env = dict(
        os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(ids)
    )
    if (
        subprocess.check_output(
            [c.python_bin, "-c", probe], env=env, text=True
        ).splitlines()
        != pair
    ):
        raise ValueError("CUDA device mapping differs from selected UUIDs")
    return ids


def prepare_dataset(source, output, max_context_length=0):
    src = source.expanduser().resolve()
    jsonl = src / "traces.jsonl" if src.is_dir() else src
    if not jsonl.is_file():
        raise ValueError(f"Missing traces.jsonl at {jsonl}")
    out = output.expanduser().resolve()
    weka_dir = out / "weka"
    if weka_dir.exists() and any(weka_dir.iterdir()):
        raise ValueError(f"Output directory already populated: {weka_dir}")
    weka_dir.mkdir(parents=True, exist_ok=True)
    source_digest = hashlib.sha256()
    accepted = {}
    skipped = 0
    total_requests = 0
    subagent_groups = 0
    peak_context = 0
    with jsonl.open("rb") as stream:
        for line_no, raw in enumerate(stream, 1):
            source_digest.update(raw)
            if not raw.strip():
                continue
            tree = json.loads(raw)
            ident = tree["id"]
            if Path(f"{ident}.json").name != f"{ident}.json":
                raise ValueError(f"Invalid tree id at line {line_no}")
            if ident in accepted:
                raise ValueError(f"Duplicate tree id {ident!r} at line {line_no}")
            tree_peak = 0
            tree_reqs = 0
            tree_subagents = 0
            for item in tree["requests"]:
                if item["type"] == "subagent":
                    tree_subagents += 1
                    for req in item["requests"]:
                        tree_peak = max(tree_peak, req["in"] + req["out"])
                        tree_reqs += 1
                else:
                    tree_peak = max(tree_peak, item["in"] + item["out"])
                    tree_reqs += 1
            if max_context_length > 0 and tree_peak > max_context_length:
                skipped += 1
                continue
            filename = f"{ident}.json"
            (weka_dir / filename).write_bytes(raw)
            accepted[ident] = {
                "file": filename,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "peak_context": tree_peak,
                "requests": tree_reqs,
            }
            total_requests += tree_reqs
            subagent_groups += tree_subagents
            peak_context = max(peak_context, tree_peak)
    if not accepted:
        raise ValueError("No traces matched the selected criteria")
    manifest = {
        "source_file": str(jsonl),
        "source_sha256": source_digest.hexdigest(),
        "max_context_length": max_context_length or None,
        "stats": {
            "session_trees": len(accepted),
            "skipped_trees": skipped,
            "subagent_groups": subagent_groups,
            "requests": total_requests,
            "max_context": peak_context,
        },
        "accepted": accepted,
    }
    dump(out / "manifest.json", manifest)
    print(json.dumps({"output": str(out), **manifest["stats"]}, indent=2))


def budgets(c):
    pool = Path(c.dataset_dir)
    manifest_path = pool / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
    weka_dir = pool / "weka" if (pool / "weka").is_dir() else pool
    files = sorted(p for p in weka_dir.glob("*.json") if p.name != "manifest.json")
    if not files and (pool / "traces.jsonl").is_file():
        raise ValueError(
            f"{pool} contains raw traces.jsonl without unpacked weka/*.json; run: "
            f"python3 {Path(__file__).name} prepare-dataset --source {pool} --output {pool}-pool"
        )
    index = {}
    digest = hashlib.sha256()
    for path in files:
        raw = path.read_bytes()
        fingerprint = hashlib.sha256(raw)
        digest.update(fingerprint.digest())
        tree = json.loads(raw)
        ident = tree["id"]
        if ident in index:
            raise ValueError(f"Duplicate tree {ident}")
        if "accepted" in manifest:
            entry = manifest["accepted"][ident]
            if (
                entry["file"] != path.name
                or entry.get("sha256", fingerprint.hexdigest())
                != fingerprint.hexdigest()
            ):
                raise ValueError(f"Manifest mismatch: {path}")
        index[ident] = {
            str(i): (
                {str(j): q["out"] for j, q in enumerate(r["requests"])}
                if r["type"] == "subagent"
                else {"None": r["out"]}
            )
            for i, r in enumerate(tree["requests"])
        }
    if not index or (
        "accepted" in manifest and index.keys() != manifest["accepted"].keys()
    ):
        raise ValueError("Empty or incomplete Weka pool")
    return index, digest.hexdigest()


def run(c, pair):
    if not (Path(c.model_path) / "tokenizer.json").is_file():
        raise ValueError("Router requires tokenizer.json in the local model directory")
    if c.sglang_dir and not (Path(c.sglang_dir) / "python/sglang").is_dir():
        raise ValueError("--sglang-dir must contain python/sglang")
    for exe in (c.router_bin, c.master_bin, c.python_bin, c.aiperf_bin):
        if not shutil.which(exe):
            raise ValueError(f"Missing executable: {exe}")
    index, digest = budgets(c)
    frozen = {
        k: v
        for k, v in vars(c).items()
        if k
        not in (
            "gpus",
            "resume_run",
            "arms",
            "actions",
            "output_dir",
            "max_pinned_gpu_ratio",
            "kv_control_cache_limits",
        )
    }
    code = hashlib.sha256()
    for src in sorted(ROOT.glob("*.py")):
        code.update(src.read_bytes())
    frozen.update(
        gpu_assignment=pair, pool_sha256=digest, benchmark_sha256=code.hexdigest()
    )
    root = Path(c.output_dir)
    if c.resume_run:
        target = Path(c.resume_run)
        if json.loads((target / "settings.json").read_text()) != frozen:
            raise ValueError("Resume settings, dataset or GPU assignment differs")
    else:
        root.mkdir(parents=True, exist_ok=True)
        target = Path(
            tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=root)
        )
    print(target, flush=True)
    with (target / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not c.resume_run:
            subprocess.run(
                [c.client_python, ROOT / "overlay.py", target / "overlay"], check=True
            )
            dump(target / "budgets.json", index)
            dump(target / "settings.json", frozen)
        spill = Path(c.ssd_dir)
        spill.mkdir(parents=True, exist_ok=True)
        for name in c.arms:
            if (target / name).exists():
                if c.resume_run:
                    path = target / name
                    if json.loads(
                        (path / "complete.json").read_bytes()
                    ) != arm_settings(c, name):
                        raise ValueError(f"Existing arm settings differ: {name}")
                    verify_replay(path)
                    print(f"Preserving existing arm {name}", flush=True)
                    continue
                raise FileExistsError(target / name)
            if (
                devices(
                    argparse.Namespace(**(vars(c) | {"gpus": ",".join(pair)})), False
                )
                != pair
            ):
                raise ValueError("GPU availability changed")
            with tempfile.TemporaryDirectory(prefix="ax-") as td:
                arm(
                    c,
                    target / name,
                    spill / (target.name + "-" + name),
                    pair,
                    cuda_ordinals(c, pair),
                    Path(td) / "events",
                )


def main():
    args = cli()
    if args.command == "prepare-dataset":
        prepare_dataset(args.source, args.output, args.max_context_length)
        return
    if args.command == "summarize":
        compare(args.run_dir)
        return
    c = resolve(args)
    dry = args.command == "dry-run"
    pair = devices(c, dry)
    if dry:
        root = Path(c.resume_run or c.output_dir) / "PREVIEW"
        print(
            json.dumps(
                {
                    a: commands(
                        c,
                        root / a,
                        Path(c.ssd_dir) / ("PREVIEW-" + a),
                        pair,
                        a.startswith("orchestrated"),
                        Path("/tmp/ax-preview/events"),
                    )
                    for a in c.arms
                },
                indent=2,
            )
        )
    else:
        run(c, pair)


if __name__ == "__main__":
    os.umask(0o077)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except (
        ValueError,
        KeyError,
        OSError,
        subprocess.CalledProcessError,
        RuntimeError,
    ) as exc:
        sys.exit(f"error: {exc}")
