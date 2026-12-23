# TokenOrchestrator Experiments & Dataset Provenance

Phase 0 dataset, workload, baseline configuration, and evaluation harness documentation following `research-area-standard/standard.md`.

## Directory Layout

- `experiments/configs/baselines.json` — declarative baseline definitions (`sglang_naive`, `sglang_rfc_base`, `triplekv_style`, `flatcake_style`, `token_orchestrator_no_feedback`, `token_orchestrator_online`, `token_orchestrator_ideal_timing`).
- `scripts/benchmark/generate_long_context_traces.py` — deterministic 256K–512K long-context Weka trace pool builder.
- `scripts/benchmark/prepare_rl_rollout_pool.py` — converts open-source multi-turn coding agent parquet datasets into grouped (`instance_id`) Offline RL Rollout replay pools.
- `scripts/benchmark/rl_rollout_replay.py` — controlled Offline RL Rollout replay driver supporting both `passive` mode and bidirectional `feedback` mode (`Router -> Harness`).
- `scripts/benchmark/parse_metrics.py` — unified metrics parser outputting JSON/CSV with throughput, TTFT/E2E/ITL (`mean`, `p50`, `p95`, `p99`, `max`), Linker SSD stall time, DRAM utilization & eviction, physical SSD read/write bytes, recompute ratio, RL step time, fairness audit, and SHA-256 provenance.
- `test/manual/test_token_orchestrator_eval.py` — CPU unit tests for all scripts above.

Raw run artifacts (`experiments/raw/`), logs (`experiments/logs/`), datasets, model weights, and temporary SSD pools are strictly excluded from Git.

## Phase 0 Existing Pool Audit (AgentX 128K on PKU-IC)

Legacy directory: `/home/youweizhuo/lemon/workspace/TokenCace/sglang-agentx-20261115/`

### Pool Format & Stats

- Top-level `pools/manifest.json`: `seed=20261115`, `context=131072`, `full_trees_only=true`, `source_sha256=29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276`.
- `development-qualified`: **61 traces**, **1,914 requests** (`s`: 1,873, `subagent`: 30, `n`: 11), input tokens min=128, p50=70,080, p95=110,464, max=129,920; output tokens p50=373, max=13,621. One trace (`23a576b18cd4bacef3d1aa138b060b9407ce`) rejected for exceeding 131,072 context with output margin.
- `holdout-qualified`: **20 traces**, **569 requests** (`s`: 552, `subagent`: 9, `n`: 8), input tokens min=256, p50=65,728, p95=110,208, max=126,720; output tokens p50=442, max=13,727.
- Per-trace JSON schema (`weka/0000.json`): `{id, models, block_size: 64, hash_id_scope: "local", requests: [{t, model, in, out, hash_ids, api_time, type, ttft}]}`.

### Page-Cache Clearing Mechanism & Audit Findings

- Mechanism: `LD_PRELOAD` wrapper `discard-bucket-pages.so` intercepts `pread`, `pread64`, `preadv`, and `preadv64` on `*.bucket` files matching `TOKENCAKE_SSD_CACHE_DISCARD_ROOT`, invoking `posix_fadvise(fd, start, end - start, POSIX_FADV_DONTNEED)` and emitting `TOKENCAKE_BUCKET_DISCARD pid=... reads=... bytes=... failures=...` on process exit.
- **Critical findings from Phase 0 audit**:
  1. Legacy `io-discard-v3/discard-bucket-pages.c` hardcoded `allowed = "/data/youweizhuo/sglang-1111-pku.K9QwDL-"` (rebuilt in `TokenCache/bin/discard-bucket-pages.so` to allow `/data/youweizhuo/tokencache_ssd_tmp_`).
  2. `/home/youweizhuo/lemon` is backed by userspace `fuse2fs` without `O_DIRECT`, which throttled writes to 113 MiB/s and kept reads hot in XFS page cache (`md1` physical read delta = 0 MiB despite `POSIX_FADV_DONTNEED`). Ephemeral `trap`-cleaned SSD pools must live on native XFS `/data/youweizhuo/tokencache_ssd_tmp_<run>_<pid>` (`/dev/md1`).
  3. Legacy `qualify_model.py` set `MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY="none"`; all TokenOrchestrator runs use bounded `fifo` (or `lru`) eviction.

### Legacy Exported Metrics

- `summarize_profile.py` (AIPerf `profile_export.jsonl`): window bounds from `lifecycle.jsonl`, `requests_per_s`, `output_tokens_per_s`, `ttft`/`e2e`/`itl` **p95 only**. (Replaced by `parse_metrics.py`, which adds `mean`, `p50`, `p95`, `p99`, `max`.)
- `summarize_calibration.py` (`telemetry.jsonl`): Prometheus HiCache/Engine/Store counters, `engine_disk_read_bytes`, `block_device_read_bytes`, 60s activity bins.
- `summarize_actions.py` (`lifecycle.jsonl`): explicit control decisions, router receipts, worker operation outcomes.

## Prepared Phase 0 Datasets (Verified on PKU-IC)

All datasets staged under `PKU-IC:/home/youweizhuo/lemon/workspace/TokenCache/datasets/` with matching SHA-256 checksums against `Trifoliate-bzh:/data/zhuohang/dataset/tokenorchestrator/`.

### 1. `long_context_256k_512k/` (`Qwen3-8B` Long-Context Study)

- Source: `semianalysisai/cc-traces-weka-062126/traces.jsonl` (393 real production Claude Code traces, `block_size=64`).
- Filter: `[262144, 524288]` peak input tokens with `margin_tokens=4096`, `seed=20261223`, `matched_candidates=101`.
- `development`: **24 traces**, 4,482 reqs (77 subagent), `trace_max_in`: min=266,624, p50=385,920, p95=507,200, max=515,968.
- `holdout`: **12 traces**, 1,342 reqs (33 subagent), `trace_max_in`: min=273,280, p50=379,904, p95=439,808, max=478,528.
- SHA-256:
  - `manifest.json`: `142c38cd48d4b67cc1fb5b1978f21e5bd403d437bd8fcf419969a358553d4ea9`
  - `development/traces.jsonl`: `479074aa04a8ef9a0b5202fc95f622c832e5db57e29e28afb685c41ffb2fdff7`
  - `holdout/traces.jsonl`: `7fafc7efd4bf854925951c42af673946de0ec060db94d9194ecfc2b7e8cbb2b5`

### 2. `rl_rollout_swerebench/` (Primary Offline RL Rollout Controlled Replay)

- Source: `nebius/SWE-rebench-openhands-trajectories` (generated by `Qwen3-Coder-480B-A35B-Instruct`, 1,823 repos, OpenHands v0.54.0 with function calling; downloaded on `Trifoliate-bzh` via `HF_ENDPOINT=https://hf-mirror.com`, zero proxy traffic).
  - `trajectories.parquet`: `14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1`
- Grouping: two-pass streaming reader over 67,074 rows / 6,306 unique `instance_id`s (6,225 eligible with `>=4` rollouts), `min_group_size=4`, `rollouts_per_group=8`, `max_groups=64`, `max_turns=48`, `max_context_tokens=120000`, `seed=20261223`.
- Pool stats: **64 groups × up to 8 rollouts = 493 trajectories**, **23,273 turns**, 274 resolved / 219 unresolved (65 `exit_status != "submit"`, of which 19 resolved), mean 47.21 turns/traj, peak context min=23,080, p50=45,097, p95=69,023, max=103,982.
- SHA-256:
  - `manifest.json`: `ecf4f03a5811f7ff32c4fa95baf92b8fa30456d9d1725b4c8315c69f5b4cf260`
  - `rl_pool.jsonl`: `339fb89b1b0882aef53bf89f8d62749ebbfb5997b43b0b5db7277e96396dd4b6`

### 3. `rl_rollout_swegym/` (Secondary Offline RL Rollout Pool)

- Source: `SWE-Gym/OpenHands-Sampled-Trajectories` (downloaded on `Trifoliate-bzh` via `HF_ENDPOINT=https://hf-mirror.com`, zero proxy traffic).
  - `data/train.raw-00000-of-00003.parquet`: `29d038b0c34eb0e50a19730f3cf3daa5a156c2d7e9c871c01b568acbab6aae07`
  - `data/train.raw-00001-of-00003.parquet`: `64a5d435b777a47e2544de1cc3bf61e5452bab1237fc43e70220e13f2f901516`
  - `data/train.raw-00002-of-00003.parquet`: `1e388384f0dbf65421b53ef37d4f92c10e1e458f597bf61326fa047b8e21b597`
- Grouping: real `instance_id` prompt groups (`min_group_size=4`, `rollouts_per_group=8`, `max_groups=64`, `max_turns=32`, `max_context_tokens=120000`, `seed=20261223`).
- Pool stats: **64 groups × 8 parallel trajectories = 512 trajectories**, **8,370 turns**, 52 resolved, 460 early-stop, mean 16.35 turns/traj, peak context p50=12,682, p95=40,407, max=70,303.
- Tool/sandbox wait durations are sampled deterministically from tool-type lognormal priors (`bash_test`, `bash_build`, `bash_grep_read`, `editor`, `bash_other`, `submit`) and withheld from online schedulers unless `--ideal-timing` is explicitly passed.
- SHA-256:
  - `manifest.json`: `b44dc3874b87b39d9d811114494a454dd7079d596b0da4b4e5163f5514d118b3`
  - `rl_pool.jsonl`: `a59e03dea0a51161d8eddcb9712ae4c7d0ef417ff09bda373217f3d2ce966d94`
