# Benchmark Results Summary

## Serving Performance

| Run | req/s | prompt tok/s | out tok/s | total tok/s | TTFT mean/p50/p95/p99 (s) | E2E mean/p50/p95/p99 (s) | TPOT mean/p50/p95/p99 (ms) | ITL mean/p50/p95/p99 (ms) | RL Step (s) / Straggler |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_c56_sglang_naive` | 0.5375 | 24050.1 | 236.03 | 24286.1 | 45.18 / 43.41 / 63.14 / 73.04 | 91.05 / 71.24 / 207.87 / 302.85 | 95.0 / 91.0 / 136.8 / 345.2 | 95.0 / 91.0 / 136.8 / 345.2 | - / - |
| `02_c56_token_orchestrator_online` | 0.6021 (+12.0%) | 31467.9 | 281.03 (+19.1%) | 31748.9 (+30.7%) | 34.45 / 5.70 / 266.80 / 381.84 [p95 (+322.5%)] | 69.92 / 32.61 / 316.82 / 430.89 [p95 (+52.4%)] | 65.1 / 60.2 / 115.0 / 171.8 | 65.1 / 60.2 / 115.0 / 171.8 | - / - |

## Storage, KVCache & Fairness

| Run | L1/L2/L3 Hit | SSD Hit (raw/net) | DRAM Util (mean/max) | Evict cyc/keys/tok | SoftPin (max/mean) | Promo (GB) | NVMe R/W (GB) & amp | Linker Stall (s) | Prefetch tok (tot/hit) | Recomp / Fallback tok | Skew / Switch | Evict Pol / NVMe OK / Warn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `01_c56_sglang_naive` | 0.7% / 0.0% / 93.5% | 70.8% / 77.2% | 82.8% / 85.0% | 28 / 29,979 / 11.70M | 0 / 0.0 | 0.0 | 1638.6 / 96.9 (1.98x) | 511.9 | - / - | 10.6% / - | 1.016 / 10.6% | `fifo` / no / 2 |
| `02_c56_token_orchestrator_online` | 51.7% / 0.0% / 41.8% | 53.6% / 66.8% | 82.7% / 85.0% | 53 / 56,951 / 7.93M | 0 / 0.0 | 9.3 | 741.3 / 182.3 (1.50x) | 310.9 (-39.3%) | - / - | 12.6% / - | 1.080 / 11.2% | `fifo` / no / 3 |

## Provenance

| Run | `requests_sha256` | `report_sha256` |
|---|---|---|
| `01_c56_sglang_naive` | `9f7ead11008fbcd6...` | `b6c3e61a8bc31dc2...` |
| `02_c56_token_orchestrator_online` | `eb5995ffab46b422...` | `294ddfc6566926c2...` |
