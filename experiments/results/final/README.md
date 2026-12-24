# TokenOrchestrator Final Evaluation Archive (`2×TP2`, PKU-IC)

> **Status**: **28/28 completed runs archived** (82 structured JSON/JSONL files, `b278095` uniform schema, `0` secrets, `0` raw logs).

All runs use bounded `fifo` eviction (never `none`), native XFS ephemeral SSD pools on `/dev/md1` with `preadv` + `POSIX_FADV_DONTNEED` page-cache discard, and uniform `parse_metrics.py` (`b278095`) reporting **all four quantiles (`mean / p50 / p95 / p99`)** for **TTFT, E2E, TPOT, and ITL**, all four throughput metrics (`req/s`, `prompt tok/s`, `out tok/s`, `total tok/s`), and complete storage / KVCache telemetry.

## Executive Summary (Best Paired `token_orchestrator_online` vs `sglang_naive`)

| Track | Workload & Hardware (`2×TP2`, GPUs `0–3`) | Throughput Delta | Latency Delta (TTFT / E2E / TPOT) | Storage & L1 Locality | Full Tables |
|---|---|---|---|---|---|
| **Track B (Crown Jewel)** | **RL Rollout `P=12, G=4`, `Qwen3-32B`** (`dram=16G/r, C=48`, 1 step uncensored, `2,281` reqs / `61.44M` tok) | **Step `-43.1%` (`1.76×`)**; ALL 4 tok/s **`+75.6%`** (`10,808 → 18,980` tot/s) | TTFT **`120.9×` mean / `202.0×` p50 / `85.4×` p95 / `51.6×` p99**; E2E **`10.7×` mean / `22.9×` p50**; TPOT **`3.80×` mean / `5.95×` p99** | **`/dev/md1` read `50.60 TB → 166.8 GB` (`-99.67%`, `303.3×` less)**; Stall `6,393.7 → 35.8s` (`178.5×` less); L1 **`16.4% → 95.4%`** | [md](track_b_rl_p12.md) · [csv](track_b_rl_p12.csv) |
| **Track B** | **RL Rollout `P=6, G=4`, `Qwen3-32B`** (`dram=16G/r, C=24`, 2 steps, `2,272` reqs / `53.93M` tok) | **Step `-14.0%`** (`1,746.8 → 1,503.0s`); ALL 4 tok/s **`+16.2%`** (`15,591 → 18,120` tot/s) | TTFT **`11.4×` mean / `15.8×` p95 / `10.1×` p99**; E2E **`2.46×` mean / `2.49×` p99**; TPOT **`2.67×` p99** | **`/dev/md1` read `15.55 TB → 110.5 GB` (`-99.29%`, `140.7×` less)**; Write **`-24.9%`** (`628 → 472 GB`); Stall `2,074.6 → 24.6s`; L1 **`58.7% → 95.5%`** | [md](track_b_rl_p6.md) · [csv](track_b_rl_p6.csv) |
| **Track D** | **Long Context `256K–512K`, `Qwen3-8B`** (`dram=16G/r, C=16, start=0.4–0.7`) | **`req/s +111.9%` (`2.12×` vs Naive; `3.61×` vs FlatCake)**; **`out/s +76.7%`**; `tot/s +4.1%` (`+69.0%` vs FlatCake) | TTFT **`3.32×` mean / `2.66×` p50 / `2.01×` p95 / `2.39×` p99**; E2E **`2.79×` mean / `2.45×` p50 / `2.00×` p95 / `2.15×` p99** | L1 **`1.1% → 24.2%`** (`0.0%` FlatCake); Offload **`-74.6%`** (`7,592 → 1,930s`); Write **`-38.6%`**; Stall **`-31.0%`**; Queue **`3.24×` lower** | [md](track_d_long_context_8b_512k.md) · [csv](track_d_long_context_8b_512k.csv) |
| **Track C (MoE Saturated)** | **Online Coding `128K`, `Qwen3-30B-A3B`** (`dram=18G/r, C=56`) | **`req/s +12.0%`**, **`out/s +19.1%`**, **`prompt/s +30.8%`**, **`tot/s +30.7%`** (`16.36M → 23.15M` tok, **`+41.5%`**) | TTFT **`-23.7%` mean / `7.61×` p50** (Turn 1+: **`13.8×` p50**); E2E **`-23.2%` mean / `2.18×` p50**; TPOT **`4/4` better (`2.01×` p99)** | L1 **`0.7% → 51.7%`** (`70×`); **`/dev/md1` read `-54.8%`** (`1,639 → 741 GB`); Stall **`-39.3%`**; Queue **`19.6×` lower** | [md](track_c_moe_c56.md) · [csv](track_c_moe_c56.csv) |
| **Track C (Low Pressure)** | **Online Coding `128K`, `Qwen3-30B-A3B`** (`dram=18G/r, C=24`, L1-abundant zero-regression check) | **`req/s +0.3%`**, **`out/s +7.2%`**, **`tot/s +1.9%`** | TTFT **`-16.0%` mean / `-18.9%` p99**; E2E `4/4` better; TPOT `4/4` better (`-10.2%` p95) | L1 `90.7% → 91.0%`; `/dev/md1` read **`-15.3%`**; SSD share `-15.0 pp` | [md](track_c_moe_c24.md) · [csv](track_c_moe_c24.csv) |
| **Track A (Gated)** | **Online Coding `128K`, `Qwen3-32B`** (`dram=48G/r, C=24`, `phase3f` vs `02_sglang_native_sync`) | **`tot/s +6.6%`**, **`prompt/s +6.8%`** (`5.60M → 6.98M` tok, **`+24.8%`**); `req/s -3.4%` (`149 → 163` total reqs) | TTFT **`-21.4%` mean / `-60.6%` p50** (Turn 1+: **`44.6s / 21.4s p50`** vs `90.3s / 84.7s`); E2E **`-22.6%` mean / `-52.9%` p50** | L1 **`0.0% → 25.2%`**; **`/dev/md1` read `-78.7%`** (`2,251 → 479 GB`); SSD share **`59.7% → 15.0%`**; Stall **`-27.4%`**; Queue **`6.5×` lower** | [md](track_a_online_coding_32b.md) · [csv](track_a_online_coding_32b.csv) |
| **Track A (Pre-Gate `v3`)** | **Online Coding `128K`, `Qwen3-32B`** (`6f3d976` without working-set gate, vs all 4 baselines) | **`req/s +4.4%`**, **`out/s +1.5%`**, **`tot/s +6.4%`** (beats Native, RFC Base, TripleKV, FlatCake) | TTFT `4/4` better (`p95 -5.3%`, `p99 -8.8%`); E2E `4/4` better (`p95 -12.3%`) | `/dev/md1` read **`-10.7%`** (`2,251 → 2,011 GB`); SSD share `49.7%` (vs `59.7%` Native Sync) | [md](track_a_online_coding_32b.md) · [csv](track_a_online_coding_32b.csv) |

## Track-by-Track Ablation & Total Work Highlights

Detailed Turn-0 vs Turn-1+ TTFT distributions, total prompt/output tokens, unique sessions, and top-10 session turn depths are archived in [`total_work_and_turn_stats.json`](total_work_and_turn_stats.json).

### Track A: `Qwen3-32B` Online Coding `128K` ([`track_a_online_coding_32b.md`](track_a_online_coding_32b.md))
- **Matched Native provenance**: `01_sglang_native_p0` (pre-`tcp_sync_load`) and `02_sglang_native_sync` (`2b9c46c`) match within noise (`0.1875 req/s`, `8,437 vs 8,438 tot/s`, `L1=0.0%`).
- **Pre-gate selectivity vs unthrottled promotion**: `06_token_orchestrator_v3_pre_gate` (`19.8 GB` promo, `16` evicts, `49.7%` SSD) beat all four baselines (`02..05`), whereas `12_ablation_p2f_unthrottled_promo` (`277.9 GB` promo, `46` evicts, `68.2%` SSD) degraded strictly monotonically with FIFO displacement.
- **Working-set admission & optional feedback ablation**:
  - `08_token_orchestrator_online` pushed GPU L1 `0.0% → 25.2%`, cut `/dev/md1` reads by `-78.7%` (`478.5 GB`), drove top session depth from `7 → 15` turns (`+24.8%` prompt work), and cut Turn 1+ TTFT `90.3/84.7s → 44.6/21.4s` (at the expected cost of cold Turn-0 queueing `181.6s`, raising overall TTFT p95/p99).
  - `07_token_orchestrator_no_feedback` (hints/events optional ablation) still lifted L1 to `19.5%` and cut `/dev/md1` reads `-52.0%` (`1,080.8 GB`); enabling bidirectional feedback cut reads an extra `2.26×`.
  - `09_token_orchestrator_ideal_timing` (ideal-timing reference upper bound ONLY) reached `9,686 tot/s (+14.8%)`, `0.1938 req/s (+3.4%)`, `94.5 out/s (+8.0%)`, `L1=31.1%`, `-33.6%` stall.
- **Gate sensitivity**: `10_ablation_p3b_loose_cohort` and `11_ablation_p3d_hard_aging` confirmed that overly loose admission or forced hard-aging preemption destroys L1 residency (`0.0%–0.3%`).

### Track B: `Qwen3-32B` Offline RL Rollout `SWE-rebench` ([`track_b_rl_p6.md`](track_b_rl_p6.md), [`track_b_rl_p12.md`](track_b_rl_p12.md))
- **`P=6, G=4` (2 steps, 48 trajs, `2,272` reqs)**:
  - `02_p6_to_static_l2_v1` (group-level cap) cut NVMe reads `-96.1%` and TTFT `-91.7%` but only cut Step Time `-8.0%` due to straggler-held wave serialization.
  - `03_p6_to_reactive_v2` (reactive live-feedback only) hit `-15.1%` on warm Step 1 (`1,395.7s`) by overlapping Wave 2, but flooded Step 0 (`1,815.6s`, `7.81 TB` reads).
  - `04_p6_to_hybrid_online` (**default `hybrid` `dae3ba8`** — per-active-trajectory budget + live Router feedback + `20s` stagger) combined both wins: **Step 0 `1,555.3s (-15.9%)`, Step 1 `1,450.8s (-11.8%)`, Mean `1,503.0s (-14.0%)`, `/dev/md1` reads `110.5 GB (-99.29%)`, L1 `95.5%`**.
  - `05_p6_to_no_feedback` (passive ablation without Router→Harness feedback: `Step 0/1 = 2,133.8 / 1,895.1s`, mean `2,014.4s`, `L1=44.2%`, `/dev/md1 = 21,367.3 GB` read, `2,970.1s` stall, `15.26s` mean TTFT): enabling bidirectional feedback (`04` vs `05`) delivered **`-25.4%` Step Time (`+34.0%` throughput), `24.6×` faster mean TTFT (`35.2×` p50), `3.36×` faster mean E2E, `193.3×` less NVMe reads (`21.37 TB → 110.5 GB`), `120.7×` less stall, and `+51.3 pp` L1 hit**.
- **`P=12, G=4` (1 step uncensored, 48 trajs, `2,281` reqs, `61.44M` prompt tok)**:
  - `06_p12_sglang_naive` required `5,735.2s (95.6m)` and thrashed `/dev/md1` for `50.60 TB` of reads (`6,393.7s` stall, `73.6s` mean TTFT).
  - `07_p12_to_hybrid_online` finished in **`3,265.8s (54.4m, -43.1%, 41.2m saved)`** with **`166.8 GB` read (`303.3×` less)**, **`35.8s` stall (`178.5×` less)**, **`0.61s` mean TTFT (`120.9×` faster)**, and **`L1=95.4%`**.

### Track C: `Qwen3-30B-A3B` MoE Online Coding `128K` ([`track_c_moe_c56.md`](track_c_moe_c56.md), [`track_c_moe_c24.md`](track_c_moe_c24.md))
- **`C=56` (saturated)**: `effective_base_cap=11` lifted L1 `0.7% → 51.7%`, raised total 660s prompt work **`+41.5%`** (`16.36M → 23.15M` tok) and max turns **`11 → 34` (`3.09×`)**, cut Turn 1+ TTFT p50 **`44.90s → 3.25s` (`13.8×`)**, swept all 4 TPOT quantiles (`-31.5%` mean / `2.01×` p99), and cut `/dev/md1` reads `-54.8%`. Cold Turn-0 queueing raised overall TTFT p95/p99 (`266.8s / 381.8s`).
- **`C=24` (L1-abundant zero-regression proof)**: `L1` stayed `90.7% → 91.0%` with zero regression (`out/s +7.2%`, `TTFT mean -16.0% / p99 -18.9%`, E2E & TPOT improved across all 4 quantiles, `/dev/md1` reads `-15.3%`).

### Track D: `Qwen3-8B` Long Context `256K–512K` ([`track_d_long_context_8b_512k.md`](track_d_long_context_8b_512k.md))
- **`C=16, start=0.4–0.7` (`mean_in=218.6K / max 386K`)**:
  - `04_c16_ablation_p3f_fixed64k_cap` exposed that dividing `l1_cap` by fixed `64K` overestimated concurrency (`12` vs `2–3` ultra-long requests), collapsing L1 to `1.3%`.
  - `03_c16_token_orchestrator_online` (`phase3g` `2104e0cd` length-agnostic `ref_tok = max(65536, tokens)`) swept `req/s` (`+111.9%`), `out/s` (`+76.7%`), TTFT `4/4` (`-69.8%` mean / `-50.2%` p95 / `-58.2%` p99), and E2E `4/4` (`-64.2%` mean / `-49.9%` p95 / `-53.6%` p99), beating `02_c16_flatcake_style` by **`3.61×` req/s / `4.80×` mean TTFT**.
  - `05_c8_start0_sglang_naive` confirms low-pressure `start=0.0, C=8` stays L1-abundant (`92.5%` L1, `0.0 GB` SSD read).

## Hardware, Methodology & Provenance Notes

1. **Cluster Topology (`2×TP2`)**: All runs used GPUs `0–3` on `PKU-IC` (`A100-02`, 8× A100-SXM4-80GB, 4× Samsung NVMe in software RAID0 `/dev/md1`). GPUs `4–7` were occupied by external users during expansion, ablation, and RL phases, so `4×TP2` scaling was deferred.
2. **GDS Audit (`kvcache-ai/Mooncake#6197`)**: Hardware supports PCIe Gen4 NVMe, but `nvidia_fs` is not installed and `/data/youweizhuo` is XFS on software RAID0 `/dev/md1` (`gdscheck -p`: `NVMe: Unsupported`, `use_compat_mode: true`). All comparisons therefore run apples-to-apples on the shared POSIX/TCP storage path; hardware GDS DMA is orthogonal/complementary.
3. **Fairness & Deadlock Fix (`tcp_sync_load=True`)**: Commit `2b9c46c` fixes Mooncake 0.3.14's `TcpTransport` synchronous-`cudaMemcpy` vs `NCCL AllReduce` deadlock symmetrically for all TCP `TP>1` `layer_wise` arms regardless of hints. `01_sglang_native_p0` vs `02_sglang_native_sync` confirms identical throughput (`0.1875 req/s`, `8,437 vs 8,438 tot/s`).
4. **NVMe Read Verification**: Tracks A, B, and D `C=16` all achieved `block_device_read_ratio = 85.5%–99.8%` (`physical_nvme_verified=True`). Track C (`Qwen3-30B-A3B`) recorded matched `block_device_read_ratio` of `56.5%–60.2%` across both `naive` (`0.6021` / `0.5660`) and `token_orchestrator_online` (`0.5795` / `0.5645`), triggering the automated `< 85%` audit flag symmetrically (`nvme_ok=no`).
5. **Control Audit**: AgentX tracks recorded minor benign `HTTP 400` lifecycle control rejections on cancelled/end-of-window requests (e.g., `34/530` on `08_token_orchestrator_online`, `60/1565` on `02_c56_token_orchestrator_online`, `25/285` on `03_c16_token_orchestrator_online`), with `0` `HTTP 5xx`, `0` request errors, and bit-identical greedy token consistency hashes across paired arms.
6. **Integrity Verification**: Verify all archived tables, JSON/JSONL artifacts, and `README.md` with:
   ```bash
   cd experiments/results/final && sha256sum -c SHA256SUMS
   ```
