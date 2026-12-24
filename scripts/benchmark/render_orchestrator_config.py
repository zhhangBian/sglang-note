#!/usr/bin/env python3
"""Render Router orchestrator and per-worker Linker Path-A hint configs.

Matches:
  - `sgl-router/sgl-kv-orchestrator/src/config.rs` (`#[serde(deny_unknown_fields)]`)
  - `python/sglang/srt/mem_cache/storage/mooncake_store/linker_hint_receiver.py`
    (per-worker `receiver-{idx}.json` requiring `endpoint`, `secret`, `workers`,
    `pool`, and `namespace`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets
from typing import Any


DEFAULT_LIMITS: dict[str, int] = {
    "max_sessions": 4096,
    "max_branches": 8192,
    "max_requests": 16384,
    "max_token_material_bytes": 256 << 20,
    "max_claims": 16384,
    "max_intents": 16384,
    "max_identifier_bytes": 128,
    "max_components": 8,
}


def load_baselines(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def render_configs(
    baselines_cfg: dict[str, Any],
    baseline_name: str,
    hint_endpoint: str,
    worker_urls: list[str],
    tenant: str = "default",
    storage_pool: str = "mooncake-shared",
    namespace: str = "default",
    master_metrics_url: str | None = None,
    control_bearer: str | None = None,
    hint_secret: str | None = None,
    bytes_per_token: int | None = None,
    max_prefetch_bps: int | None = None,
    max_prefetch_concurrency: int | None = None,
    max_ttl_ms: int = 120000,
) -> dict[str, Any]:
    baselines = baselines_cfg["baselines"]
    if baseline_name not in baselines:
        raise KeyError(f"Unknown baseline '{baseline_name}'. Valid: {sorted(baselines)}")
    spec = baselines[baseline_name]

    # Safety invariant: ideal timing may ONLY be enabled for token_orchestrator_ideal_timing.
    to_cfg = dict(spec.get("token_orchestrator") or {})
    if to_cfg.get("allow_ideal_timing") and baseline_name != "token_orchestrator_ideal_timing":
        raise ValueError(f"allow_ideal_timing=true is forbidden for non-ideal baseline '{baseline_name}'")

    if not spec.get("orchestrator_enabled"):
        return {
            "baseline": baseline_name,
            "router_policy": spec["router_policy"],
            "actions": spec["actions"],
            "orchestrator_config": None,
            "receiver_configs": [],
            "rl_dispatch_mode": spec.get("rl_dispatch_mode", "passive"),
        }

    bearer = control_bearer or secrets.token_hex(24)
    secret = hint_secret or secrets.token_hex(24)

    if bytes_per_token is not None:
        to_cfg["bytes_per_token"] = bytes_per_token
    if max_prefetch_bps is not None:
        to_cfg["global_prefetch_budget_bps"] = max_prefetch_bps
    if max_prefetch_concurrency is not None:
        to_cfg["per_worker_prefetch_concurrency"] = max_prefetch_concurrency
    if to_cfg.get("enabled"):
        to_cfg.setdefault("max_pin_ttl_ms", max_ttl_ms)

    orchestrator_config: dict[str, Any] = {
        "caller_id": tenant,
        "control_bearer": bearer,
        "hint_endpoint": hint_endpoint,
        "hint_secret": secret,
        "max_prefetch_objects": 4096,
        "queue_capacity": 4096,
        "max_operations": 8192,
        "max_workers": max(4, len(worker_urls) or 4),
        "max_engine_bytes": 4 << 20,
        "rpc_timeout_ms": 5000,
        "poll_ms": 250,
        "operation_ttl_ms": 60000,
        "session_idle_ms": 30 * 60 * 1000,
        "limits": dict(DEFAULT_LIMITS),
        "token_orchestrator": to_cfg,
    }

    linker_extra = dict(spec.get("linker_config") or {})
    if max_prefetch_bps is not None:
        linker_extra["max_prefetch_bps"] = max_prefetch_bps
    if max_prefetch_concurrency is not None:
        linker_extra["max_prefetch_concurrency"] = max_prefetch_concurrency

    # Per-worker receiver-{idx}.json matching linker_hint_receiver.py keys.
    receiver_configs: list[dict[str, Any]] = []
    if spec.get("enable_linker_hints", True):
        for w_url in worker_urls:
            rcfg: dict[str, Any] = {
                "endpoint": hint_endpoint,
                "secret": secret,
                "workers": [w_url],
                "pool": storage_pool,
                "namespace": namespace,
                "max_ttl_ms": max_ttl_ms,
                "telemetry_interval_ms": 500,
                **linker_extra,
            }
            if master_metrics_url:
                rcfg["master_metrics_url"] = master_metrics_url
            receiver_configs.append(rcfg)

    return {
        "baseline": baseline_name,
        "router_policy": spec["router_policy"],
        "actions": spec["actions"],
        "orchestrator_config": orchestrator_config,
        "receiver_configs": receiver_configs,
        "rl_dispatch_mode": spec.get("rl_dispatch_mode", "passive"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path, required=True, help="Path to baselines.json")
    parser.add_argument("--baseline", required=True, help="Baseline key in baselines.json")
    parser.add_argument("--hint-endpoint", default="tcp://127.0.0.1:29500")
    parser.add_argument("--worker-url", action="append", default=[], help="Repeatable worker URL")
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--storage-pool", default="mooncake-shared")
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--bytes-per-token", type=int, default=None)
    parser.add_argument("--max-prefetch-bps", type=int, default=None)
    parser.add_argument("--max-prefetch-concurrency", type=int, default=None)
    parser.add_argument("--max-ttl-ms", type=int, default=120000)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_baselines(args.baselines)
    rendered = render_configs(
        baselines_cfg=cfg,
        baseline_name=args.baseline,
        hint_endpoint=args.hint_endpoint,
        worker_urls=args.worker_url,
        tenant=args.tenant,
        storage_pool=args.storage_pool,
        namespace=args.namespace,
        bytes_per_token=args.bytes_per_token,
        max_prefetch_bps=args.max_prefetch_bps,
        max_prefetch_concurrency=args.max_prefetch_concurrency,
        max_ttl_ms=args.max_ttl_ms,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if rendered["orchestrator_config"] is not None:
        (args.out_dir / "orchestrator.json").write_text(
            json.dumps(rendered["orchestrator_config"], indent=2) + "\n", encoding="utf-8"
        )
    for idx, rcfg in enumerate(rendered["receiver_configs"]):
        (args.out_dir / f"receiver-{idx}.json").write_text(
            json.dumps(rcfg, indent=2) + "\n", encoding="utf-8"
        )
    summary = {k: v for k, v in rendered.items() if k not in ("orchestrator_config", "receiver_configs")}
    summary["has_orchestrator_config"] = rendered["orchestrator_config"] is not None
    summary["receiver_config_count"] = len(rendered["receiver_configs"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
