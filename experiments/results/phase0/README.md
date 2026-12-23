# Phase 0 Baseline Calibration — PKU-IC (`2xTP2`, `Qwen3-32B`, AgentX 128K)

Strictly paired baseline calibration runs comparing **SGLang Native (Direct Linker)** (`sglang_naive`) against **RFC Base (`feat/session-kv-hints-all-in-one`)** (`sglang_rfc_base`) on `PKU-IC` (8×A100-SXM4-80GB) under real NVMe SSD pressure (`POSIX_FADV_DONTNEED` OS page-cache discard enabled, Mooncake `fifo` SSD quota).

## Environment & Provenance

- **Host**: `PKU-IC` (Dual Xeon 8352Y 64c, 881 GiB RAM, Rocky Linux 8.9, Kernel `4.18.0-513.5.1.el8_9`, `MOONCAKE_OFFLOAD_USE_URING=false`).
- **GPUs**: `0,1,2,3` (`2xTP2` symmetric PXB pairs `(0,1)` and `(2,3)` on NUMA0, NVLink P2P).
- **Storage**: Ephemeral Mooncake SSD pools mounted on native XFS RAID0 NVMe `/dev/md1` (`/data/youweizhuo/tokencache_ssd_tmp_*`) via `with_ssd_cleanup.sh` (deleted immediately on exit; 0 leftovers). Persistent artifacts stored under `/home/youweizhuo/lemon/workspace/TokenCache`.
- **Model**: `Qwen3-32B` BF16 (`131,072` context via YaRN 4.0, `page_size=64`, `256 KiB/token`, `--attention-backend flashinfer`).
- **Dataset**: AgentX 128K `development-qualified` (`61` trees, Turn-0 start `0.0..0.0`, `seed=20261223`, deterministic `marker-id=linker-tp2-v1`, `manifest.json` SHA-256 `36efe2b8a3e6be62efb7e1c8359cf1714351695c9a6a6848e32dc3ce36c6779b`).
- **Code & Binaries**:
  - `sglang-note` commit: `049d40f512` (`feat/token-orchestrator`)
  - Router binary: `sgl-router-phase1` (`443314d`, SHA-256 `70cced0635a30df0fa5391e8342431df7c7e83a13b99f0891513788b76c2abbc`, `token_orchestrator.enabled=false` for both arms)
  - Page-cache discard shim: `discard-bucket-pages.so` (SHA-256 `156c2520f2ab7946950fb4b37444a2a0b4a4283795e2f2008941e4d034be69c0`)
- **Mooncake Calibration**: `48 GiB/rank` (`192 GiB` cluster DRAM), `eviction_high_watermark=0.85` (`163.2 GiB` active DRAM), `eviction_ratio=0.05`, `ssd_max_gb=200/worker`, `ssd_buffer_gb=16`, `eviction_policy=fifo`, TCP transport (16 IO threads / 16 lanes/peer), `concurrency=24`, `duration=660s`, `stabilize=180s` (`480.0s` steady-state window).
  - Calibration sweep on `SGLang Native`: `6 GiB/rank` → `84.9%` SSD hit share; `20 GiB/rank` → `79.2%`; **`48 GiB/rank` → `51.1%` (Native) / `57.8%` (RFC Base)** (within 35%–70% target regime, 0 errors/timeouts).

## Steady-State Comparison (`480.0s` window `[180s, 660s]`)

| Metric | SGLang Native (`p0_final_native`) | RFC Base (`p0_final_rfc_base`) | Delta (RFC vs Native) |
|---|---:|---:|---:|
| Arrivals / Completions / Failed | `87 / 90 / 0` | `89 / 91 / 0` | `+1.1%` comp, `0` err |
| Throughput (`req/s`) | `0.1875` | `0.1896` | `+1.12%` |
| Output Throughput (`tok/s`) | `92.13` | `87.68` | `-4.83%` |
| Prompt Throughput (`tok/s`) | `8,345.0` | `8,478.2` | `+1.60%` |
| TTFT mean / p50 / p95 / p99 (s) | `85.07 / 84.47 / 135.50 / 149.51` | `81.87 / 77.27 / 129.02 / 140.30` | `-3.76% / -8.53% / -4.78% / -6.16%` |
| E2E mean / p50 / p95 / p99 (s) | `124.23 / 116.33 / 232.57 / 368.90` | `123.90 / 109.68 / 264.15 / 394.73` | `-0.27% / -5.72% / +13.58% / +7.00%` |
| ITL mean / p50 / p95 / p99 (ms) | `62.88 / 56.77 / 115.95 / 195.26` | `64.13 / 61.79 / 111.75 / 133.71` | `+1.99% / +8.85% / -3.63% / -31.52%` |
| Master SSD Hit Share (raw / net-inf\*) | `51.10%` / `54.86%` | `57.84%` / `61.57%` | `+6.74 pp` (`ssd_hit +28.9%`) |
| Physical `/dev/md1` Read (GB) | `2,135.98` (`98.88%` of proc IO) | `2,208.85` (`98.88%` of proc IO) | `+3.41%` |
| Physical `/dev/md1` Write (GB) | `129.26` (`99.78%` of proc IO) | `129.91` (`99.73%` of proc IO) | `+0.50%` |
| Linker SSD Stall (TP0 sum / rank-s) | `389.96s` / `791.68` | `360.41s` / `740.45` | `-7.58%` / `-6.47%` |
| Queue Wait Mean (s) | `82.31s` (`96.8%` of TTFT) | `81.78s` (`99.9%` of TTFT) | `-0.65%` |
| DRAM Evictions (cycles / mem keys) | `14` / `15,024` (`4.03M` tok) | `30` / `31,833` (`4.17M` tok) | `+114.3%` cycles / `+111.9%` keys |
| Mooncake Promotions Completed | `0 GB` | `140.94 GB` (`16,801` objs, `0` fail) | live (`145` prefetch, `136` pin) |
| Engine Cache Hit / Recompute Ratio | `80.27%` / `18.62%` | `80.90%` / `17.85%` | `+0.63 pp` / `-0.77 pp` |
| TP0 Input Overhead (s) | `0.486s` | `0.496s` | `+0.009s` (zero CPU regression) |
| Worker Requests & Skew (`max/min`) | `{0:47, 1:43}` (`1.093`) | `{0:37, 1:54}` (`1.459`) | `+33.5%` worse skew |
| Worker Switch Rate | `4.72%` (`5/106`) | `6.42%` (`7/109`) | `+36.0%` worse |

\*Net-inference DRAM hit subtracts write-through offload DRAM reads (`~129 GB`) that Mooncake 0.3.14 also counts in `mem_cache_hit_bytes_total`.

## Consistency & Fairness Verification

- **Greedy output probe**: identical SHA-256 `310bc6254ee7f18b454e4246d3523204f453e535516f1ef7d1ad9d1554477dbb` across both arms (`p0_final_*_consistency.json`).
- **Turn-by-turn consistency (`p0_final_native_vs_rfc_base_compare.json`)**: `148/148` matched turns with `0` prompt token mismatches and `0` completion token mismatches; `fair=true`, `mismatches=[]`.
- **Page-cache discard**: `98.88%` of process IO reads hit physical `/dev/md1` (`2.14 TB` & `2.21 TB`) in both arms (SGLang `SIGKILL`s TP workers on teardown before the C destructor flushes `TOKENCAKE_BUCKET_DISCARD` stderr; direct counter proof was verified in `p0_cal3`: `654,370` reads / `3.09 TB` / `0` failures).
- **Control plane audit (`RFC Base`)**: `414` HTTP 200 (`43` `task_started`, `136` `sglang.pin`, `136` `request_finished`, `56` `cancel`, `27` `task_cancelled`, `16` `task_finished`), `0` `control_errors`, `0` `cleanup_errors`; `80` HTTP 400 `cancel` (`unknown intent`) were benign reaps of already-expired 2s TTL pins.

## Key Bottlenecks Identified for Phase 2 (`TokenOrchestrator`)

1. **Blind prefetch DRAM churn (`+114%` eviction cycles, `+28.9%` SSD hits)**: Promoting `140.9 GB` into an 85%-full DRAM pool (`163.2 GiB`) doubled DRAM evictions (`14 -> 30` cycles in steady state; `26 -> 42` full run) and pushed `ssd_hit_share` up `51.1% -> 57.8%`.
2. **Linker SSD stall dominance (`360–390s` TP0 / `740–792` rank-s in `480s`)**: Physical NVMe reads (`4.45–4.60 GB/s`, `~2.2×` read amplification, `l3_congestion=0.791`, `t_io_queue_s=6.33s`) account for `>96%` of TTFT via queue wait (`~82s`).
3. **Multi-worker load skew (`1.093 -> 1.459`)**: Prefix-only routing piled `54 vs 37` requests onto worker-1 under RFC Base, driving `+13.6%` p95 E2E tail regression.
4. **Telemetry gap caught**: `cluster_feedback.json` reported `l2_utilization=0.0` despite Master DRAM sitting at `84.5%` (`162.3/192 GB`), prioritized for Phase 2 fix before running `TokenOrchestrator`.

## Archived Files

- `phase0_final_2xtp2_summary.csv` — side-by-side summary CSV from `parse_metrics.py`
- `p0_final_native_vs_rfc_base_compare.json` — `compare_runs.py` consistency, fairness, and delta report
- `p0_final_{native,rfc_base}_parsed_metrics.json` — full parsed steady-state metrics + artifact SHA-256 provenance
- `p0_final_{native,rfc_base}_launch.json` — complete launch plans and provenance digests
- `p0_final_{native,rfc_base}_consistency.json` — greedy output probe verification
- `p0_final_rfc_base_{capabilities,cluster_feedback}.json` — live Router->Linker feedback snapshots
