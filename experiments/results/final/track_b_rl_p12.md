# Benchmark Results Summary

## Serving Performance

| Run | req/s | prompt tok/s | out tok/s | total tok/s | TTFT mean/p50/p95/p99 (s) | E2E mean/p50/p95/p99 (s) | TPOT mean/p50/p95/p99 (ms) | ITL mean/p50/p95/p99 (ms) | RL Step (s) / Straggler |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `06_p12_sglang_naive` | 0.3977 | 10713.1 | 94.63 | 10807.7 | 73.63 / 67.30 / 176.24 / 209.39 | 102.71 / 90.84 / 244.85 / 337.04 | 144.9 / 112.4 / 337.8 / 407.3 | 121.7 / 40.5 / 62.8 / 3338.3 | 5735.2 / 1.107 |
| `07_p12_to_hybrid_online` | 0.6985 (+75.6%) | 18813.9 | 166.18 (+75.6%) | 18980.1 (+75.6%) | 0.61 / 0.33 / 2.06 / 4.06 [p95 (-98.8%)] | 9.56 / 3.97 / 38.91 / 74.67 [p95 (-84.1%)] | 38.1 / 36.7 / 51.9 / 68.5 | 37.5 / 33.5 / 39.8 / 155.8 | 3265.8 (-43.1%) / 1.884 |

## Storage, KVCache & Fairness

| Run | L1/L2/L3 Hit | SSD Hit (raw/net) | DRAM Util (mean/max) | Evict cyc/keys/tok | SoftPin (max/mean) | Promo (GB) | NVMe R/W (GB) & amp | Linker Stall (s) | Prefetch tok (tot/hit) | Recomp / Fallback tok | Skew / Switch | Evict Pol / NVMe OK / Warn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `06_p12_sglang_naive` | 16.4% / 0.0% / 79.8% | 83.6% / 86.7% | 82.4% / 85.2% | 206 / 77,023 / 51.16M | 0 / 0.0 | 0.0 | 50595.2 / 709.0 (3.02x) | 6393.7 | - / - | 3.8% / - | 1.086 / - | `fifo` / yes / 0 |
| `07_p12_to_hybrid_online` | 95.4% / 0.0% / 0.8% | 6.4% / 7.9% | 69.1% / 85.4% | 163 / 60,190 / 2.68M | 2,118 / 86.8 | 107.5 | 166.8 / 640.4 (0.80x) | 35.8 (-99.4%) | - / - | 3.8% / - | 1.113 / - | `fifo` / yes / 0 |

## Provenance

| Run | `requests_sha256` | `report_sha256` |
|---|---|---|
| `06_p12_sglang_naive` | `24ffc286a3457834...` | `49fa2619b5b23531...` |
| `07_p12_to_hybrid_online` | `8a19629e63211cc2...` | `992213e18924a89f...` |
