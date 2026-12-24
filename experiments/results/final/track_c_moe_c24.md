# Benchmark Results Summary

## Serving Performance

| Run | req/s | prompt tok/s | out tok/s | total tok/s | TTFT mean/p50/p95/p99 (s) | E2E mean/p50/p95/p99 (s) | TPOT mean/p50/p95/p99 (ms) | ITL mean/p50/p95/p99 (ms) | RL Step (s) / Straggler |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `03_c24_sglang_naive` | 0.6167 | 41528.7 | 398.73 | 41927.4 | 1.32 / 0.54 / 4.29 / 14.55 | 23.33 / 10.26 / 107.56 / 169.92 | 33.7 / 31.9 / 51.9 / 61.2 | 33.7 / 31.9 / 51.9 / 61.2 | - / - |
| `04_c24_token_orchestrator_online` | 0.6188 (+0.3%) | 42295.1 | 427.45 (+7.2%) | 42722.6 (+1.9%) | 1.11 / 0.56 / 3.71 / 11.80 [p95 (-13.4%)] | 22.89 / 10.14 / 103.32 / 164.60 [p95 (-3.9%)] | 32.3 / 30.4 / 46.6 / 59.9 | 32.3 / 30.4 / 46.6 / 59.9 | - / - |

## Storage, KVCache & Fairness

| Run | L1/L2/L3 Hit | SSD Hit (raw/net) | DRAM Util (mean/max) | Evict cyc/keys/tok | SoftPin (max/mean) | Promo (GB) | NVMe R/W (GB) & amp | Linker Stall (s) | Prefetch tok (tot/hit) | Recomp / Fallback tok | Skew / Switch | Evict Pol / NVMe OK / Warn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `03_c24_sglang_naive` | 90.7% / 0.0% / 4.9% | 49.1% / 92.0% | 82.8% / 84.9% | 29 / 31,181 / 2.03M | 0 / 0.0 | 0.0 | 141.4 / 98.4 (1.36x) | 43.4 | - / - | 4.5% / - | 1.710 / 2.4% | `fifo` / no / 2 |
| `04_c24_token_orchestrator_online` | 91.0% / 0.0% / 4.7% | 34.1% / 57.3% | 81.9% / 84.9% | 19 / 20,511 / 1.94M | 0 / 0.0 | 2.3 | 119.8 / 97.5 (1.46x) | 43.3 (-0.3%) | - / - | 4.3% / - | 2.256 / 1.9% | `fifo` / no / 3 |

## Provenance

| Run | `requests_sha256` | `report_sha256` |
|---|---|---|
| `03_c24_sglang_naive` | `0ddd59b7466319fe...` | `54ab184b3627d207...` |
| `04_c24_token_orchestrator_online` | `cd4588d0515df090...` | `8b774e6e0c900bb9...` |
