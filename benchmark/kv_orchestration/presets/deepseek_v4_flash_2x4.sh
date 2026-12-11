#!/usr/bin/env bash
set -euo pipefail
mode=${1:-dry-run}
if (( $# )); then shift; fi
root=$(cd "$(dirname "$0")/.." && pwd)
exec "${PYTHON_BIN:-python3}" "$root/run_bench.py" "$mode" \
  --num-workers 2 --tp-size 4 \
  --dtype auto --trust-remote-code \
  --page-size 256 --context-length 262144 \
  --mem-fraction-static 0.85 \
  --dram-gib-per-rank 12 --ssd-gib-per-rank 256 \
  --concurrency 128 --duration-s 1200 --warmup-s 180 \
  --mooncake-protocol rdma --ssd-dir "${SSD_DIR:-/mnt/nvme/kv-linker-ssd}" \
  --extra-engine-args "--moe-runner-backend marlin" \
  "$@"
