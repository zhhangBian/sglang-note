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

    # Verify live Router-feedback cold-group admission helper.
    fb_ok = mod.FeedbackState(l2_utilization=0.60, l3_congestion=0.45, recommended_dispatch="normal")
    assert mod.should_admit_cold_group(fb_ok, 0.80, 0.50) is True
    assert mod.should_admit_cold_group(mod.FeedbackState(l2_utilization=0.60, l3_congestion=0.55, recommended_dispatch="normal"), 0.80, 0.50) is False
    assert mod.should_admit_cold_group(mod.FeedbackState(l2_utilization=0.80, l3_congestion=0.10, recommended_dispatch="normal"), 0.80, 0.50) is False
    assert mod.should_admit_cold_group(mod.FeedbackState(l2_utilization=0.10, l3_congestion=0.10, recommended_dispatch="hot_only"), 0.80, 0.50) is False
    assert mod.should_admit_cold_group(mod.FeedbackState(l2_utilization=0.10, l3_congestion=0.10, recommended_dispatch="throttle"), 0.80, 0.50) is False

    # Verify single-token word filler stays ~1.0x and shares exact group prefixes.
    p_a = mod.make_prompt_text("grp-0", "r0", 200, 50, 0)
    p_b = mod.make_prompt_text("grp-0", "r1", 200, 50, 0)
    p_c = mod.make_prompt_text("grp-1", "r0", 200, 50, 0)
    wa, wb, wc = p_a.split(), p_b.split(), p_c.split()
    assert len(wa) == 250
    assert wa[:200] == wb[:200]
    assert wa[:200] != wc[:200]
    assert len(mod.make_assistant_filler("r0", 0, 64).split()) == 64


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
            assert report["performance"]["total_tokens_per_s"] > report["performance"]["output_tokens_per_s"]
            assert report["performance"]["rl_rollout"]["step_count"] == 2
            assert report["performance"]["ttft_ms"]["p99"] is not None
            for stat in ("mean", "p50", "p95", "p99"):
                assert report["performance"]["e2e_ms"][stat] is not None
                assert report["performance"]["tpot_ms"][stat] is not None
            assert report["performance"]["itl_ms"]["n"] > 0
            assert report["provenance"]["requests_sha256"]
            if mode == "feedback":
                assert report["performance"]["rl_rollout"]["feedback_headers_seen"] > 0
                assert report["performance"]["rl_rollout"]["suppress_l3_emitted_steps"] >= 1
        csv_lines = (tmp / "summary.csv").read_text(encoding="utf-8").splitlines()
        assert "total_tokens_per_s" in csv_lines[0]
        assert "tpot_mean_ms" in csv_lines[0]
        assert "tpot_p99_ms" in csv_lines[0]
        assert "nvme_read_amp" in csv_lines[0]
        assert "master_soft_pin_key_count_max" in csv_lines[0]
        assert "l1_cache_hit_ratio" in csv_lines[0]
        assert "l2_cache_hit_ratio" in csv_lines[0]
        assert "l3_cache_hit_ratio" in csv_lines[0]
        assert "recompute_fallback_tokens" in csv_lines[0]
        assert "prefetched_tokens" in csv_lines[0]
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
                    'sglang:prompt_tokens_histogram_sum{tp_rank="0"} 0\n'
                    'sglang:prompt_tokens_histogram_sum{tp_rank="1"} 0\n'
                    'sglang:uncached_prompt_tokens_histogram_sum{tp_rank="0"} 0\n'
                    'sglang:cached_tokens_total{cache_source="device",tp_rank="0"} 0\n'
                    'sglang:evicted_tokens_total{tp_rank="0"} 0\n'
                    'sglang:evicted_tokens_total{tp_rank="1"} 0\n'
                    'sglang:linker_forward_wait_seconds_sum{tp_rank="0"} 0\n'
                    'sglang:linker_forward_wait_seconds_sum{tp_rank="1"} 0\n'
                    'sglang:queue_time_seconds_sum{tp_rank="0"} 0\n'
                    'sglang:queue_time_seconds_count{tp_rank="0"} 0\n'
                    'sglang:scheduler_stage_seconds_total{category="process_input_requests",tp_rank="0"} 0\n'
                    'sglang:num_requests_total{engine_type="unified",is_streaming="true",model_name="qwen3-agentx"} 0\n'
                    'sglang:prefill_effective_tokens_total{mode="input",tp_rank="0"} 0\n'
                    'sglang:prefill_effective_tokens_total{mode="device_hit",tp_rank="0"} 0\n'
                    'sglang:prefill_effective_tokens_total{mode="host_hit",tp_rank="0"} 0\n'
                    'sglang:prefill_effective_tokens_total{mode="storage_hit",tp_rank="0"} 0\n'
                    'sglang:recompute_fallback_tokens_total{tp_rank="0"} 0\n'
                    'sglang:prefetched_tokens_total{tp_rank="0"} 0\n'
                    'sglang:storage_prefetch_hit_tokens_total{tp_rank="0"} 0\n'
                ),
                "store_metrics": (
                    "mem_cache_hit_bytes_total 0\n"
                    "file_cache_hit_bytes_total 0\n"
                    "master_promotion_completed_bytes_total 0\n"
                    "master_soft_pin_key_count 4\n"
                ),
            }),
            json.dumps({
                "unix_ns": 9_000_000_000,
                "engine_disk_read_bytes": 500_000_000,
                "block_device_read_bytes": 0,
                "engine_metrics": (
                    'sglang:hicache_host_used_tokens{tp_rank="0"} 80\n'
                    'sglang:hicache_host_total_tokens{tp_rank="0"} 100\n'
                    'sglang:prompt_tokens_histogram_sum{tp_rank="0"} 10000\n'
                    'sglang:prompt_tokens_histogram_sum{tp_rank="1"} 10000\n'
                    'sglang:uncached_prompt_tokens_histogram_sum{tp_rank="0"} 2500\n'
                    'sglang:cached_tokens_total{cache_source="device",tp_rank="0"} 2000\n'
                    'sglang:evicted_tokens_total{tp_rank="0"} 320\n'
                    'sglang:evicted_tokens_total{tp_rank="1"} 320\n'
                    'sglang:linker_forward_wait_seconds_sum{tp_rank="0"} 12.5\n'
                    'sglang:linker_forward_wait_seconds_sum{tp_rank="1"} 11.5\n'
                    'sglang:queue_time_seconds_sum{tp_rank="0"} 20.0\n'
                    'sglang:queue_time_seconds_count{tp_rank="0"} 10\n'
                    'sglang:scheduler_stage_seconds_total{category="process_input_requests",tp_rank="0"} 1.2\n'
                    'sglang:num_requests_total{engine_type="unified",is_streaming="true",model_name="qwen3-agentx"} 42\n'
                    'sglang:prefill_effective_tokens_total{mode="input",tp_rank="0"} 2500\n'
                    'sglang:prefill_effective_tokens_total{mode="device_hit",tp_rank="0"} 2000\n'
                    'sglang:prefill_effective_tokens_total{mode="host_hit",tp_rank="0"} 3000\n'
                    'sglang:prefill_effective_tokens_total{mode="storage_hit",tp_rank="0"} 2500\n'
                    'sglang:recompute_fallback_tokens_total{tp_rank="0"} 64\n'
                    'sglang:prefetched_tokens_total{tp_rank="0"} 512\n'
                    'sglang:storage_prefetch_hit_tokens_total{tp_rank="0"} 256\n'
                ),
                "store_metrics": (
                    "mem_cache_hit_bytes_total 400\n"
                    "file_cache_hit_bytes_total 600\n"
                    "master_promotion_completed_bytes_total 128\n"
                    "master_soft_pin_key_count 12\n"
                ),
            }),
        ]) + "\n", encoding="utf-8")
        (tmp / "worker.log").write_text("TOKENCAKE_BUCKET_DISCARD pid=123 reads=10 bytes=1048576 failures=0\n", encoding="utf-8")
        (tmp / "router.log").write_text(
            "\x1b[32mINFO\x1b[0m request_id=r1 method=POST path=/v1/chat/completions worker=\"http://127.0.0.1:28744\"\n"
            "\x1b[32mINFO\x1b[0m request_id=r2 method=POST path=/v1/chat/completions worker=\"http://127.0.0.1:28745\"\n"
            "\x1b[32mINFO\x1b[0m request_id=r3 method=POST path=/v1/chat/completions worker=\"http://127.0.0.1:28745\"\n",
            encoding="utf-8",
        )
        with (tmp / "lifecycle.jsonl").open("a", encoding="utf-8") as lf:
            lf.write(json.dumps({"kind": "dispatch", "context": {"request_id": "r1", "session_id": "s1"}}) + "\n")
            lf.write(json.dumps({"kind": "dispatch", "context": {"request_id": "r2", "session_id": "s1"}}) + "\n")
            lf.write(json.dumps({"kind": "dispatch", "context": {"request_id": "r3", "session_id": "s1"}}) + "\n")
            lf.write(json.dumps({"kind": "control", "status": 400}) + "\n")
            lf.write(json.dumps({"kind": "cleanup_error", "error": "timeout"}) + "\n")

        report_json = subprocess.check_output([
            sys.executable, str(SCRIPTS / "parse_metrics.py"), str(tmp), "--duration", "10",
        ], text=True)
        report = json.loads(report_json)
        assert report["storage_and_engine"]["worker_switch_source"] == "router.log+lifecycle.jsonl"
        assert report["storage_and_engine"]["consecutive_pairs"] == 2
        assert report["storage_and_engine"]["worker_switches"] == 1
        assert report["storage_and_engine"]["worker_switch_rate"] == 0.5
        assert report["fairness_audit"]["physical_nvme_verified"] is False
        assert report["fairness_audit"]["control_audit"]["control_non_2xx"] == 1
        assert report["fairness_audit"]["control_audit"]["cleanup_errors"] == 1
        assert any("non-2xx" in w for w in report["fairness_audit"]["warnings"])
        assert any("cleanup_error" in w for w in report["fairness_audit"]["warnings"])

        # Verify physical_nvme_verified passes via block_device_read_ratio >= 0.85 even without discard log flush,
        # and verify net-inference ssd_hit_share subtracts write-through bytes.
        (tmp / "worker.log").unlink()
        trows = [json.loads(line) for line in (tmp / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
        trows[0]["block_device_write_bytes"] = 0
        trows[1]["block_device_read_bytes"] = 490_000_000  # 98% of 500_000_000
        trows[1]["block_device_write_bytes"] = 100
        (tmp / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in trows) + "\n", encoding="utf-8")
        nvme_rep = json.loads(subprocess.check_output([
            sys.executable, str(SCRIPTS / "parse_metrics.py"), str(tmp), "--duration", "10",
        ], text=True))
        assert nvme_rep["fairness_audit"]["physical_nvme_verified"] is True
        assert nvme_rep["storage_and_engine"]["block_device_read_ratio"] == 0.98
        assert nvme_rep["storage_and_engine"]["nvme_read_amp"] == round(490_000_000 / 600, 4)
        assert not any("POSIX_FADV_DONTNEED" in w for w in nvme_rep["fairness_audit"]["warnings"])
        assert nvme_rep["storage_and_engine"]["ssd_hit_share_net_inference"] == 0.6667

        # Verify Direct Linker Mooncake Master DRAM gauge fallback when hicache_host_* is absent.
        mrows = [
            {
                "unix_ns": 1_500_000_000,
                "engine_metrics": 'sglang:num_requests_total{engine_type="unified"} 0\n',
                "store_metrics": "master_allocated_bytes 100\nmaster_total_capacity_bytes 200\nmaster_evicted_size_bytes_mem 10\n",
            },
            {
                "unix_ns": 8_500_000_000,
                "engine_metrics": 'sglang:num_requests_total{engine_type="unified"} 5\n',
                "store_metrics": "master_allocated_bytes 170\nmaster_total_capacity_bytes 200\nmaster_evicted_size_bytes_mem 55\n",
            },
        ]
        (tmp / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in mrows) + "\n", encoding="utf-8")
        mrep = json.loads(subprocess.check_output([
            sys.executable, str(SCRIPTS / "parse_metrics.py"), str(tmp), "--duration", "10",
        ], text=True))
        assert mrep["storage_and_engine"]["dram_utilization"]["mean"] == 0.675
        assert mrep["storage_and_engine"]["dram_utilization"]["max"] == 0.85
        assert mrep["storage_and_engine"]["dram_evicted_bytes"] == 45.0
        assert report["performance"]["total_tokens_per_s"] == 1100.0
        assert report["performance"]["ttft_ms"]["p50"] == 140.0
        assert report["performance"]["ttft_ms"]["p99"] == 190.0
        for stat in ("mean", "p50", "p95", "p99"):
            assert report["performance"]["tpot_ms"][stat] is not None
        assert report["storage_and_engine"]["dram_evicted_tokens"] == 320.0
        assert report["storage_and_engine"]["master_soft_pin_key_count_max"] == 12.0
        assert report["storage_and_engine"]["master_soft_pin_key_count_mean"] == 8.0
        assert report["storage_and_engine"]["prefetched_tokens"] == 512.0
        assert report["storage_and_engine"]["prefetch_hit_tokens"] == 256.0
        assert report["storage_and_engine"]["linker_ssd_stall_s"] == 12.5
        assert report["storage_and_engine"]["linker_ssd_stall_s_rank_sum"] == 24.0
        assert report["storage_and_engine"]["queue_wait_mean_s"] == 2.0
        assert report["storage_and_engine"]["tp0_input_overhead_s"] == 1.2
        assert report["storage_and_engine"]["gpu_cache_hit_ratio"] == 0.2
        assert report["storage_and_engine"]["l1_cache_hit_ratio"] == 0.2
        assert report["storage_and_engine"]["l2_cache_hit_ratio"] == 0.3
        assert report["storage_and_engine"]["l3_cache_hit_ratio"] == 0.25
        assert report["storage_and_engine"]["master_promotion_completed_bytes"] == 128.0
        assert report["storage_and_engine"]["process_io_read_bytes"] == 500_000_000.0
        assert report["storage_and_engine"]["block_device_read_bytes"] == 0.0
        assert report["storage_and_engine"]["recompute_ratio"] == 0.25
        assert report["storage_and_engine"]["recompute_fallback_tokens"] == 64.0
        assert report["storage_and_engine"]["ssd_hit_share_of_l2_l3"] == 0.6
        assert report["storage_and_engine"]["worker_requests"]["0"] == 42.0
        assert report["fairness_audit"]["bucket_discard"]["reads"] == 10
        assert any("none" in w.lower() for w in report["fairness_audit"]["warnings"])
        assert any("fuse2fs" in w.lower() or "page cache" in w.lower() for w in report["fairness_audit"]["warnings"])


def test_baselines_config_valid() -> None:
    cfg_path = REPO_ROOT / "experiments" / "configs" / "baselines.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["common"]["mooncake_eviction_policy"] in ("fifo", "lru")
    assert cfg["common"]["page_cache_discard"] is True
    cal = cfg["workloads"]["agentx_128k_qwen3_32b"]["calibrated_2xtp2"]
    assert cal["dram_gib_per_rank"] == 48
    assert cal["concurrency"] == 24
    assert cal["eviction_high_watermark"] == 0.85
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


def test_render_configs_and_ideal_timing_guard() -> None:
    cfg_path = REPO_ROOT / "experiments" / "configs" / "baselines.json"
    mod = _load_module("render_orchestrator_config", SCRIPTS / "render_orchestrator_config.py")
    cfg = mod.load_baselines(cfg_path)
    required_orch_keys = {
        "caller_id", "control_bearer", "hint_endpoint", "hint_secret",
        "max_prefetch_objects", "queue_capacity", "max_operations", "max_workers",
        "max_engine_bytes", "rpc_timeout_ms", "poll_ms", "operation_ttl_ms",
        "session_idle_ms", "limits", "token_orchestrator",
    }
    for name in cfg["baselines"]:
        rendered = mod.render_configs(cfg, name, "tcp://127.0.0.1:29500", ["http://127.0.0.1:30001", "http://127.0.0.1:30002"])
        if name == "sglang_naive":
            assert rendered["orchestrator_config"] is None
            assert rendered["receiver_configs"] == []
        else:
            oc = rendered["orchestrator_config"]
            assert set(oc.keys()) == required_orch_keys
            assert len(rendered["receiver_configs"]) == 2
            assert rendered["receiver_configs"][0]["workers"] == ["http://127.0.0.1:30001"]
            assert rendered["receiver_configs"][1]["workers"] == ["http://127.0.0.1:30002"]
            assert rendered["receiver_configs"][0]["pool"] == "mooncake-shared"
            assert rendered["receiver_configs"][0]["namespace"] == "default"
            to = oc["token_orchestrator"]
            if name == "token_orchestrator_ideal_timing":
                assert to["allow_ideal_timing"] is True
            else:
                assert to["allow_ideal_timing"] is False
            if name == "triplekv_style":
                assert to["shadow_cost_gating_enabled"] is False
                assert to["l3_throttle_enabled"] is False
                assert rendered["receiver_configs"][0]["max_prefetch_concurrency"] == 16
                assert rendered["receiver_configs"][0]["max_prefetch_bps"] == 0
            if name.startswith("token_orchestrator_"):
                assert rendered["receiver_configs"][0]["max_prefetch_concurrency"] == 1
                assert rendered["receiver_configs"][0]["max_prefetch_bps"] == 1073741824
            if name == "flatcake_style":
                assert to["dynamic_prefetch_enabled"] is False
                assert to["static_dram_max_tokens"] == 32768
    # Verify safety guard rejects allow_ideal_timing on non-ideal baseline.
    bad_cfg = json.loads(json.dumps(cfg))
    bad_cfg["baselines"]["token_orchestrator_online"]["token_orchestrator"]["allow_ideal_timing"] = True
    try:
        mod.render_configs(bad_cfg, "token_orchestrator_online", "tcp://127.0.0.1:29500", ["http://127.0.0.1:30001"])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for allow_ideal_timing on online baseline")


def test_run_agentx_linker_dry_run_and_guards() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        out = tmp / "dry"
        subprocess.check_call([
            sys.executable, str(SCRIPTS / "run_agentx_linker.py"),
            "--workload", "long_context_256k_512k_qwen3_8b",
            "--baseline", "token_orchestrator_online",
            "--out-dir", str(out),
            "--model-path", str(tmp / "Qwen3-8B"),
            "--pool-dir", str(tmp / "pool"),
            "--router-bin", str(tmp / "sgl-router"),
            "--mooncake-master", str(tmp / "mooncake_master"),
            "--discard-so", str(tmp / "discard-bucket-pages.so"),
            "--ssd-dir", str(tmp / "ssd_tmp"),
            "--gpus", "0,1", "--tp", "1", "--workers", "2",
            "--dram-gib-per-rank", "12",
            "--dry-run",
        ])
        launch = json.loads((out / "launch.json").read_text(encoding="utf-8"))
        assert launch["mooncake_environment"]["MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY"] == "fifo"
        assert launch["page_cache_discard"] is True
        assert launch["context_length"] == 524288
        assert launch["global_segment_bytes"] == (12 * 1 << 30)
        assert "--enable_offload=true" in launch["master_cmd"]
        assert "--promotion_admission_threshold=2" in launch["master_cmd"]
        assert "--promotion_max_per_heartbeat=1" in launch["master_cmd"]
        assert launch["mooncake_environment"]["MC_TCP_LANES_PER_PEER"] == "16"
        assert launch["mooncake_environment"]["MC_TCP_STATUS_TIMEOUT_SEC"] == "300"
        assert launch["mooncake_environment"]["MC_TCP_PROGRESS_TIMEOUT_SEC"] == "300"
        assert launch["mooncake_environment"]["MC_TCP_ADMISSION_TIMEOUT_MS"] == "60000"
        assert "--no-gpu-telemetry" in launch["aiperf_cmd"]
        assert "--chat-routing" in launch["router_cmd"]
        assert "--stream-idle-timeout-secs" in launch["router_cmd"]
        assert launch["worker_cmds"][0]["ssd_dir"].endswith("worker-0")
        assert launch["worker_cmds"][1]["ssd_dir"].endswith("worker-1")
        wcmd = launch["worker_cmds"][0]["cmd"]
        assert "--enable-session-radix-cache" in wcmd
        assert "--enable-unified-cache-external-linker" in wcmd
        assert "--enable-hierarchical-cache" not in wcmd
        assert "--kv-events-config" in wcmd
        acmd = launch["aiperf_cmd"]
        assert acmd[acmd.index("--trajectory-start-max-ratio") + 1] == "0.0"
        assert (out / "orchestrator.json").is_file()
        assert (out / "receiver-0.json").is_file()
        assert (out / "receiver-1.json").is_file()
        rcfg0 = json.loads((out / "receiver-0.json").read_text(encoding="utf-8"))
        assert rcfg0["master_metrics_url"].endswith("/metrics")
        assert rcfg0["max_ttl_ms"] == 120000
        ocfg = json.loads((out / "orchestrator.json").read_text(encoding="utf-8"))
        assert ocfg["token_orchestrator"]["max_pin_ttl_ms"] == 120000

        # Verify map_lifecycle_mode aligns with Dec 16 agentx_lifecycle.py choices.
        runner_mod = _load_module("run_agentx_linker", SCRIPTS / "run_agentx_linker.py")
        assert runner_mod.map_lifecycle_mode("all") == "pin_prefetch"
        assert runner_mod.map_lifecycle_mode("tier_static") == "pin_prefetch"
        assert runner_mod.map_lifecycle_mode("none") == "none"
        assert runner_mod.map_lifecycle_mode("pin") == "pin"

        # Verify unbounded eviction policy is rejected by default.
        res = subprocess.run([
            sys.executable, str(SCRIPTS / "run_agentx_linker.py"),
            "--workload", "agentx_128k_qwen3_32b",
            "--baseline", "sglang_naive",
            "--out-dir", str(tmp / "bad"),
            "--model-path", str(tmp / "Qwen3-32B"),
            "--pool-dir", str(tmp / "pool"),
            "--router-bin", str(tmp / "sgl-router"),
            "--mooncake-master", str(tmp / "mooncake_master"),
            "--discard-so", str(tmp / "discard-bucket-pages.so"),
            "--ssd-dir", str(tmp / "ssd_tmp"),
            "--gpus", "0,1,2,3", "--tp", "2", "--workers", "2",
            "--eviction-policy", "none",
            "--dry-run",
        ], capture_output=True, text=True)
        assert res.returncode != 0


def test_compare_runs() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pool = tmp / "rl_pool.jsonl"
        pool.write_text(json.dumps({
            "group_id": "grp-0000", "instance_id": "repo__issue-0", "repo": "org/repo",
            "shared_prefix_tokens": 1024, "rollout_count": 2,
            "trajectories": [
                {
                    "traj_id": f"0000-r{r:02d}", "source_trajectory_id": f"s-{r}",
                    "resolved": True, "exit_status": "submit", "early_stop": False,
                    "shared_prefix_tokens": 1024, "peak_context_tokens": 2048,
                    "turns": [{"turn_idx": 0, "new_input_tokens": 128, "output_tokens": 32, "tool_kind": "editor", "tool_wait_s": 0.05}],
                }
                for r in range(2)
            ],
        }) + "\n", encoding="utf-8")
        d1, d2 = tmp / "base", tmp / "cand"
        for d, mode in ((d1, "passive"), (d2, "feedback")):
            subprocess.check_call([
                sys.executable, str(SCRIPTS / "rl_rollout_replay.py"),
                "--pool", str(pool), "--out", str(d), "--mode", mode,
                "--dry-run", "--steps", "1", "--groups-per-step", "1", "--rollouts-per-group", "2",
            ])
        out = subprocess.check_output([
            sys.executable, str(SCRIPTS / "compare_runs.py"), str(d1), str(d2),
        ], text=True)
        cmp_data = json.loads(out)
        assert cmp_data["consistency"]["matched_requests"] == 2
        assert cmp_data["consistency"]["prompt_token_mismatches"] == 0
        assert cmp_data["consistency"]["completion_token_mismatches"] == 0
        assert cmp_data["fairness_check"]["fair"] is True
        assert "total_tokens_per_s_pct" in cmp_data["delta_percent"]
        assert "prompt_tokens_per_s_pct" in cmp_data["delta_percent"]
        assert "tpot_ms_p95_pct" in cmp_data["delta_percent"]

        # Verify AIPerf turn matching uses (source_trace_id, source_outer_idx, source_inner_idx).
        a1, a2 = tmp / "aiperf1", tmp / "aiperf2"
        for idx_dir, uuid_val in ((a1, "uuid-aaa"), (a2, "uuid-bbb")):
            (idx_dir / "agentx").mkdir(parents=True)
            (idx_dir / "agentx" / "profile_export.jsonl").write_text(
                json.dumps({
                    "metadata": {
                        "phase_kind": "profiling",
                        "x_request_id": uuid_val,
                        "source_trace_id": "trace-42",
                        "source_outer_idx": 3,
                        "source_inner_idx": 1,
                        "request_start_ns": 1_000_000_000,
                        "request_end_ns": 2_000_000_000,
                    },
                    "metrics": {
                        "usage_prompt_tokens": {"value": 512, "unit": "tokens"},
                        "usage_completion_tokens": {"value": 64, "unit": "tokens"},
                        "time_to_first_token": {"value": 100.0, "unit": "ms"},
                        "request_latency": {"value": 200.0, "unit": "ms"},
                        "inter_token_latency": {"value": 10.0, "unit": "ms"},
                    },
                }) + "\n",
                encoding="utf-8",
            )
        acmp = json.loads(subprocess.check_output([
            sys.executable, str(SCRIPTS / "compare_runs.py"), str(a1), str(a2),
        ], text=True))
        assert acmp["consistency"]["matched_requests"] == 1
        assert acmp["consistency"]["prompt_token_mismatches"] == 0
        assert any("lifecycle.jsonl is missing or empty" in w for w in acmp["baseline"]["fairness_audit"]["warnings"])


def test_rl_feedback_wave_gating_and_events() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pool = tmp / "rl_pool.jsonl"
        groups = []
        for g in range(6):
            groups.append({
                "group_id": f"grp-{g:04d}",
                "instance_id": f"repo__issue-{g}",
                "repo": "org/repo",
                "shared_prefix_tokens": 8192,
                "rollout_count": 4,
                "trajectories": [
                    {
                        "traj_id": f"{g:04d}-r{r:02d}",
                        "source_trajectory_id": f"src-{g}-{r}",
                        "resolved": (r == 0),
                        "exit_status": "submit" if r == 0 else "error",
                        "early_stop": (r != 0),
                        "shared_prefix_tokens": 8192,
                        "peak_context_tokens": 32768,
                        "turns": [
                            {
                                "turn_idx": t,
                                "new_input_tokens": 2048,
                                "output_tokens": 256,
                                "tool_kind": "bash_test",
                                "tool_wait_s": 0.02,
                            }
                            for t in range(2)
                        ],
                    }
                    for r in range(4)
                ],
            })
        pool.write_text("\n".join(json.dumps(g) for g in groups) + "\n", encoding="utf-8")

        out = tmp / "rl-fb"
        subprocess.check_call([
            sys.executable, str(SCRIPTS / "rl_rollout_replay.py"),
            "--pool", str(pool), "--out", str(out),
            "--mode", "feedback", "--dry-run", "--emit-lifecycle-events",
            "--steps", "1", "--groups-per-step", "6", "--rollouts-per-group", "4",
            "--max-active-groups", "6", "--max-concurrency", "24",
            "--dram-gib-total", "64", "--bytes-per-token", "262144",
            "--l2-high-water", "0.80", "--avg-active-tokens-estimate", "32768",
            "--feedback-l2-admission-gating",
        ])
        step = json.loads((out / "rl_steps.jsonl").read_text(encoding="utf-8").strip())
        assert step["cluster_l2_tokens"] == 262144
        assert step["l2_safe_tokens"] == 209715
        assert step["feedback_admission_policy"] == "static_l2"
        assert step["feedback_l2_admission_gating"] is True
        assert step["cold_group_throttles"] > 0
        assert step["suppress_l3_emitted"] is True

        # Verify default hybrid policy enforces proactive active-trajectory headroom
        # (blocking cold-start floods) while freeing finished trajectories immediately.
        out_hybrid = tmp / "rl-fb-hybrid"
        subprocess.check_call([
            sys.executable, str(SCRIPTS / "rl_rollout_replay.py"),
            "--pool", str(pool), "--out", str(out_hybrid),
            "--mode", "feedback", "--dry-run", "--emit-lifecycle-events",
            "--steps", "1", "--groups-per-step", "6", "--rollouts-per-group", "4",
            "--max-active-groups", "6", "--max-concurrency", "24",
            "--dram-gib-total", "48", "--bytes-per-token", "262144",
            "--l2-high-water", "0.99", "--avg-active-tokens-estimate", "32768",
            "--feedback-l3-admit-threshold", "0.50", "--feedback-cold-stagger-s", "0.0",
        ])
        step_hybrid = json.loads((out_hybrid / "rl_steps.jsonl").read_text(encoding="utf-8").strip())
        assert step_hybrid["feedback_admission_policy"] == "hybrid"
        assert step_hybrid["feedback_active_traj_gating"] is True
        assert step_hybrid["feedback_l2_admission_gating"] is False
        assert step_hybrid["proactive_active_throttles"] > 0
        assert step_hybrid["trajectories_completed"] == 24
        manifest_hybrid = json.loads((out_hybrid / "run_manifest.json").read_text(encoding="utf-8"))
        assert manifest_hybrid["feedback_admission_policy"] == "hybrid"
        assert manifest_hybrid["feedback_active_traj_gating"] is True

        # Verify reactive-only policy skips proactive token cap and uses live feedback + stagger.
        out_live = tmp / "rl-fb-live"
        subprocess.check_call([
            sys.executable, str(SCRIPTS / "rl_rollout_replay.py"),
            "--pool", str(pool), "--out", str(out_live),
            "--mode", "feedback", "--dry-run", "--emit-lifecycle-events",
            "--feedback-admission-policy", "reactive",
            "--steps", "1", "--groups-per-step", "4", "--rollouts-per-group", "2",
            "--max-active-groups", "4", "--max-concurrency", "16",
            "--dram-gib-total", "16", "--bytes-per-token", "262144",
            "--l2-high-water", "0.99", "--feedback-l3-admit-threshold", "0.50",
            "--feedback-cold-stagger-s", "0.05",
        ])
        step_live = json.loads((out_live / "rl_steps.jsonl").read_text(encoding="utf-8").strip())
        assert step_live["feedback_admission_policy"] == "reactive"
        assert step_live["feedback_active_traj_gating"] is False
        assert step_live["feedback_l2_admission_gating"] is False
        assert step_live["proactive_active_throttles"] == 0
        assert step_live["feedback_l3_admit_threshold"] == 0.50
        assert step_live["feedback_cold_stagger_s"] == 0.05
        assert step_live["cold_stagger_waits"] >= 1
        assert step_live["trajectories_completed"] == 8

        events = [json.loads(line) for line in (out / "lifecycle.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        early_stops = [i for i, e in enumerate(events) if e["event"] == "session_finished" and e.get("reason") == "early_stop"]
        suppress_idxs = [i for i, e in enumerate(events) if e["event"] == "suppress_l3_write"]
        weight_idxs = [i for i, e in enumerate(events) if e["event"] == "weight_update"]
        assert len(early_stops) == 18  # 6 groups x 3 early-stop rollouts
        assert len(suppress_idxs) == 1
        assert len(weight_idxs) == 1
        assert max(early_stops) < weight_idxs[0]
        assert suppress_idxs[0] < weight_idxs[0]


def test_build_results_table_and_expansion_workloads() -> None:
    analysis_script = REPO_ROOT / "scripts" / "analysis" / "build_results_table.py"
    phase0_dir = REPO_ROOT / "experiments" / "results" / "phase0"
    if phase0_dir.is_dir():
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_md = tmp / "summary.md"
            out_csv = tmp / "summary.csv"
            out_sums = tmp / "SHA256SUMS"
            subprocess.check_call([
                sys.executable, str(analysis_script), str(phase0_dir),
                "--baseline-label", "p0_final_native",
                "--out-md", str(out_md),
                "--out-csv", str(out_csv),
                "--out-sha256sums", str(out_sums),
            ])
            md_text = out_md.read_text(encoding="utf-8")
            assert "## Serving Performance" in md_text
            assert "## Storage, KVCache & Fairness" in md_text
            assert "TPOT mean/p50/p95/p99 (ms)" in md_text
            assert "total tok/s" in md_text
            assert "L1/L2/L3 Hit" in md_text
            assert "SoftPin (max/mean)" in md_text
            assert "p0_final_native" in md_text
            assert "p0_final_rfc_base" in md_text
            assert "(+" in md_text or "(-" in md_text
            csv_lines = out_csv.read_text(encoding="utf-8").splitlines()
            assert len(csv_lines) == 3  # header + 2 phase0 runs
            for col in ("total_tokens_per_s", "tpot_mean_ms", "tpot_p99_ms", "nvme_read_amp", "l1_cache_hit_ratio", "master_soft_pin_key_count_max", "prefetched_tokens"):
                assert col in csv_lines[0]
            subprocess.check_call(["sha256sum", "-c", str(out_sums)], cwd=str(tmp))

    # Verify Qwen3-30B-A3B and Qwen3-8B expansion dry-runs + parent manifest SHA fallback.
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pool_root = tmp / "lc_pool"
        dev_dir = pool_root / "development"
        dev_dir.mkdir(parents=True)
        (pool_root / "manifest.json").write_text('{"dataset":"lc"}\n', encoding="utf-8")
        for wname, gpus, tp, dram in (
            ("agentx_128k_qwen3_30b_a3b", "0,1,2,3", "2", "18"),
            ("long_context_256k_512k_qwen3_8b", "0,1,2,3", "2", "24"),
        ):
            out = tmp / wname
            subprocess.check_call([
                sys.executable, str(SCRIPTS / "run_agentx_linker.py"),
                "--workload", wname, "--baseline", "token_orchestrator_online",
                "--out-dir", str(out),
                "--model-path", str(tmp / "model"),
                "--pool-dir", str(dev_dir),
                "--router-bin", str(tmp / "sgl-router"),
                "--mooncake-master", str(tmp / "mooncake_master"),
                "--discard-so", str(tmp / "discard.so"),
                "--ssd-dir", str(tmp / "ssd"),
                "--gpus", gpus, "--tp", tp, "--workers", "2",
                "--dram-gib-per-rank", dram, "--dry-run",
            ])
            launch = json.loads((out / "launch.json").read_text(encoding="utf-8"))
            assert launch["provenance"]["pool_manifest_sha256"] is not None
            oc = json.loads((out / "orchestrator.json").read_text(encoding="utf-8"))
            expected_bpt = 98304 if "30b" in wname else 147456
            assert oc["token_orchestrator"]["bytes_per_token"] == expected_bpt


if __name__ == "__main__":
    test_long_context_generator()
    test_split_feedback_headers()
    test_rl_replay_and_metrics_parser()
    test_aiperf_metrics_and_fairness_audit()
    test_baselines_config_valid()
    test_render_configs_and_ideal_timing_guard()
    test_run_agentx_linker_dry_run_and_guards()
    test_compare_runs()
    test_rl_feedback_wave_gating_and_events()
    test_build_results_table_and_expansion_workloads()
    print("ALL TESTS PASSED")
