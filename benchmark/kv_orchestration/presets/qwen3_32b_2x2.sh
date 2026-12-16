#!/usr/bin/env bash
set -euo pipefail
mode=${1:-dry-run}
if (( $# )); then shift; fi
root=$(cd "$(dirname "$0")/.." && pwd)
exec "${PYTHON_BIN:-python3}" "$root/run_bench.py" "$mode" --num-workers 2 --tp-size 2 --concurrency 61 \
  --attention-backend fa3 --context-length 131072 \
  --mooncake-protocol rdma --ssd-dir "${SSD_DIR:-/mnt/nvme/kv-linker-ssd}" \
  --dtype bfloat16 \
  --json-model-override-args '{"max_position_embeddings":131072,"rope_scaling":{"type":"yarn","rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}' \
  "$@"
