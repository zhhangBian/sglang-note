#!/usr/bin/env python3
"""CPU unit tests for TokenOrchestrator benchmark, dataset prep, and metrics scripts."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts" / "benchmark"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_long_context_generator() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "traces.jsonl"
        out = tmp / "pool"
        rows = []
        for i in range(6):
            peak = 262144 + i * 32768
            rows.append({
                "id": f"trace-{i:02d}",
                "models": ["claude-opus-4-8"],
                "block_size": 64,
                "hash_id_scope": "local",
                "requests": [
                    {
                        "t": float(j * 2),
                        "model": "claude-opus-4-8",
                        "in": 64000 if j < 5 else peak,
                        "out": 256,
                        "hash_ids": list(range(10)),
                        "api_time": 1.2,
                        "type": "subagent" if j == 3 else "s",
                        "ttft": 0.4,
                    }
                    for j in range(12)
                ],
            })
        src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        subprocess.check_call([
            sys.executable, str(SCRIPTS / "generate_long_context_traces.py"),
            "--source", str(src), "--out", str(out),
            "--min-tokens", "262144", "--max-tokens", "524288",
            "--dev-count", "4", "--holdout-count", "2", "--seed", "7",
        ])
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["pools"] == {"development": 4, "holdout": 2}
        assert manifest["source_sha256"] and len(manifest["source_sha256"]) == 64
        assert manifest["summary"]["development"]["trace_max_in_tokens"]["min"] >= 262144
        assert manifest["summary"]["holdout"]["trace_max_in_tokens"]["max"] <= 524288


def test_split_feedback_headers() -> None:
    mod = _load_module("rl_rollout_replay", SCRIPTS / "rl_rollout_replay.py")
    fb = mod.FeedbackState()
    fb.update_from_headers({
        "x-kv-cluster-state": json.dumps({"l2_utilization": 0.91, "l3_congestion": 0.82, "recommended_dispatch": "hot_only"}),
        "x-kv-hot-prefixes": json.dumps(["step0-grp-0001", "step0-grp-0002"]),
    })
    assert fb.l2_utilization == 0.91
    assert fb.l3_congestion == 0.82
    assert fb.recommended_dispatch == "hot_only"
    assert fb.hot_prefixes == {"step0-grp-0001", "step0-grp-0002"}
    assert fb.seen_headers == 2

    fb2 = mod.FeedbackState()
    fb2.update(json.dumps({
        "hot_prefixes": ["grp-a"],
        "l2_utilization": 0.75,
        "l3_congestion": "high",
        "t_io_queue_s": 12.3,
        "recommended_dispatch": "throttle",
    }))
    assert fb2.l3_congestion == 0.9
    assert fb2.t_io_queue_s == 12.3
    assert fb2.recommended_dispatch == "throttle"


def test_rl_replay_and_metrics_parser() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pool = tmp / "rl_pool.jsonl"
        groups = []
        for g in range(4):
            groups.append({
                "group_id": f"grp-{g:04d}",
                "instance_id": f"repo__issue-{g}",
                "repo": "org/repo",
                "shared_prefix_tokens": 2048,
                "rollout_count": 3,
                "trajectories": [
                    {
                        "traj_id": f"{g:04d}-r{r:02d}",
                        "source_trajectory_id": f"src-{g}-{r}",
                        "resolved": (r == 0),
                        "exit_status": "submit" if r == 0 else "error",
                        "early_stop": (r != 0),
                        "shared_prefix_tokens": 2048,
                        "peak_context_tokens": 4096,
                        "turns": [
                            {
                                "turn_idx": t,
                                "new_input_tokens": 256,
                                "output_tokens": 64,
                                "tool_kind": "bash_test",
                                "tool_wait_s": 0.1,
                            }
                            for t in range(3)
                        ],
                    }
                    for r in range(3)
                ],
            })
        pool.write_text("\n".join(json.dumps(g) for g in groups) + "\n", encoding="utf-8")

        for mode in ("passive", "feedback"):
            out = tmp / f"run-{mode}"
            subprocess.check_call([
                sys.executable, str(SCRIPTS / "rl_rollout_replay.py"),
                "--pool", str(pool), "--out", str(out),
                "--mode", mode, "--dry-run", "--emit-lifecycle-events",
                "--steps", "2", "--groups-per-step", "4", "--rollouts-per-group", "3",
                "--max-active-groups", "2", "--max-concurrency", "8",
            ])
            report_path = out / "parsed.json"
            subprocess.check_call([
                sys.executable, str(SCRIPTS / "parse_metrics.py"),
                str(out), "--out-json", str(report_path),
                "--append-csv", str(tmp / "summary.csv"), "--label", mode,
            ])
            report = json.loads(report_path.read_text(encoding="utf-8"))
            assert report["performance"]["completions_in_window"] == 2 * 4 * 3 * 3
            assert report["performance"]["rl_rollout"]["step_count"] == 2
            assert report["performance"]["ttft_ms"]["p99"] is not None
            assert report["performance"]["itl_ms"]["n"] > 0
            assert report["provenance"]["requests_sha256"]
            if mode == "feedback":
                assert report["performance"]["rl_rollout"]["feedback_headers_seen"] > 0
                assert report["performance"]["rl_rollout"]["suppress_l3_emitted_steps"] >= 1
        csv_lines = (tmp / "summary.csv").read_text(encoding="utf-8").splitlines()
        assert "block_device_read_bytes" in csv_lines[0]
        assert "bucket_discard_failures" in csv_lines[0]
        assert "worker_load_skew_max_over_min" in csv_lines[0]


def test_aiperf_metrics_and_fairness_audit() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "agentx").mkdir()
        (tmp / "launch.json").write_text(json.dumps({
            "source": "deadbeef",
            "mooncake_environment": {"MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY": "none"},
        }), encoding="utf-8")
        (tmp / "lifecycle.jsonl").write_text("\n".join([
            json.dumps({"kind": "phase_start", "phase": "profiling", "unix_ns": 1_000_000_000}),
            json.dumps({"kind": "phase_send_complete", "phase": "profiling", "unix_ns": 11_000_000_000}),
            json.dumps({"kind": "phase_complete", "phase": "profiling", "unix_ns": 12_000_000_000}),
        ]) + "\n", encoding="utf-8")
        rows = []
        for i in range(10):
            rows.append({
                "metadata": {
                    "phase_kind": "profiling",
                    "request_start_ns": 1_500_000_000 + i * 500_000_000,
                    "request_end_ns": 2_000_000_000 + i * 500_000_000,
                },
                "metrics": {
                    "usage_prompt_tokens": {"value": 1000, "unit": "tokens"},
                    "usage_completion_tokens": {"value": 100, "unit": "tokens"},
                    "time_to_first_token": {"value": 100.0 + i * 10, "unit": "ms"},
                    "request_latency": {"value": 500.0 + i * 20, "unit": "ms"},
                    "inter_token_latency": {"value": 10.0 + i, "unit": "ms"},
                },
            })
        (tmp / "agentx" / "profile_export.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        (tmp / "telemetry.jsonl").write_text("\n".join([
            json.dumps({
                "unix_ns": 1_100_000_000,
                "engine_disk_read_bytes": 0,
                "block_device_read_bytes": 0,
                "engine_metrics": (
                    'sglang:hicache_host_used_tokens{tp_rank="0"} 50\n'
                    'sglang:hicache_host_total_tokens{tp_rank="0"} 100\n'
                    'sglang:prompt_tokens_total{tp_rank="0"} 0\n'
                    'sglang:prompt_tokens_total{tp_rank="1"} 0\n'
                    'sglang:prefill_effective_tokens_total{tp_rank="0"} 0\n'
                    'sglang:evicted_tokens_total{tp_rank="0"} 0\n'
                    'sglang:evicted_tokens_total{tp_rank="1"} 0\n'
                    'sglang:linker_ssd_stall_seconds_total{tp_rank="0"} 0\n'
                    'sglang:linker_ssd_stall_seconds_total{tp_rank="1"} 0\n'
                ),
                "store_metrics": "master_dram_hit_bytes_total 0\nmaster_ssd_hit_bytes_total 0\n",
            }),
            json.dumps({
                "unix_ns": 9_000_000_000,
                "engine_disk_read_bytes": 500_000_000,
                "block_device_read_bytes": 0,
                "engine_metrics": (
                    'sglang:hicache_host_used_tokens{tp_rank="0"} 80\n'
                    'sglang:hicache_host_total_tokens{tp_rank="0"} 100\n'
                    'sglang:prompt_tokens_total{tp_rank="0"} 10000\n'
                    'sglang:prompt_tokens_total{tp_rank="1"} 10000\n'
                    'sglang:prefill_effective_tokens_total{tp_rank="0"} 2500\n'
                    'sglang:evicted_tokens_total{tp_rank="0"} 320\n'
                    'sglang:evicted_tokens_total{tp_rank="1"} 320\n'
                    'sglang:linker_ssd_stall_seconds_total{tp_rank="0"} 12.5\n'
                    'sglang:linker_ssd_stall_seconds_total{tp_rank="1"} 11.5\n'
                ),
                "store_metrics": "master_dram_hit_bytes_total 400\nmaster_ssd_hit_bytes_total 600\n",
            }),
        ]) + "\n", encoding="utf-8")
        (tmp / "worker.log").write_text("TOKENCAKE_BUCKET_DISCARD pid=123 reads=10 bytes=1048576 failures=0\n", encoding="utf-8")

        report_json = subprocess.check_output([
            sys.executable, str(SCRIPTS / "parse_metrics.py"), str(tmp), "--duration", "10",
        ], text=True)
        report = json.loads(report_json)
        assert report["performance"]["ttft_ms"]["p50"] == 140.0
        assert report["performance"]["ttft_ms"]["p99"] == 190.0
        assert report["storage_and_engine"]["dram_evicted_tokens"] == 320.0
        assert report["storage_and_engine"]["linker_ssd_stall_s"] == 12.5
        assert report["storage_and_engine"]["linker_ssd_stall_s_rank_sum"] == 24.0
        assert report["storage_and_engine"]["process_io_read_bytes"] == 500_000_000.0
        assert report["storage_and_engine"]["block_device_read_bytes"] == 0.0
        assert report["storage_and_engine"]["recompute_ratio"] == 0.25
        assert report["storage_and_engine"]["ssd_hit_share_of_l2_l3"] == 0.6
        assert report["fairness_audit"]["bucket_discard"]["reads"] == 10
        assert any("none" in w.lower() for w in report["fairness_audit"]["warnings"])
        assert any("fuse2fs" in w.lower() or "page cache" in w.lower() for w in report["fairness_audit"]["warnings"])


def test_baselines_config_valid() -> None:
    cfg_path = REPO_ROOT / "experiments" / "configs" / "baselines.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["common"]["mooncake_eviction_policy"] in ("fifo", "lru")
    assert cfg["common"]["page_cache_discard"] is True
    for name in (
        "sglang_naive",
        "sglang_rfc_base",
        "triplekv_style",
        "flatcake_style",
        "token_orchestrator_no_feedback",
        "token_orchestrator_online",
        "token_orchestrator_ideal_timing",
    ):
        assert name in cfg["baselines"]


if __name__ == "__main__":
    test_long_context_generator()
    test_split_feedback_headers()
    test_rl_replay_and_metrics_parser()
    test_aiperf_metrics_and_fairness_audit()
    test_baselines_config_valid()
    print("ALL TESTS PASSED")
