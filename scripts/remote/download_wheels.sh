#!/usr/bin/env bash
set -euo pipefail

# Download Python wheels on a networked machine (local or Trifoliate-bzh) using a
# domestic PyPI mirror, then optionally sync them to PKU-IC's offline wheels/ dir.
#
# Usage:
#   download_wheels.sh --out DIR [--python-version 3.12] [--platform manylinux_2_28_x86_64]
#                      [--index-url URL] [--sync-host PKU-IC] [--remote-base DIR] PKG [PKG...]

OUT_DIR="${WHEELS_OUT_DIR:-}"
PY_VER="${WHEELS_PY_VER:-3.12}"
PLATFORM="${WHEELS_PLATFORM:-manylinux_2_28_x86_64}"
INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
SYNC_HOST=""
REMOTE_BASE="${REMOTE_BASE:-/home/youweizhuo/lemon/workspace/TokenCache}"
PKGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT_DIR="$2"; shift 2 ;;
        --python-version) PY_VER="$2"; shift 2 ;;
        --platform) PLATFORM="$2"; shift 2 ;;
        --index-url) INDEX_URL="$2"; shift 2 ;;
        --sync-host) SYNC_HOST="$2"; shift 2 ;;
        --remote-base) REMOTE_BASE="$2"; shift 2 ;;
        -h|--help)
            sed -n '3,9p' "$0"
            exit 0
            ;;
        *) PKGS+=("$1"); shift ;;
    esac
done

if [[ -z "$OUT_DIR" || ${#PKGS[@]} -eq 0 ]]; then
    echo "Usage: $0 --out DIR [options] PKG [PKG...]" >&2
    exit 2
fi

mkdir -p "$OUT_DIR"
python3 -m pip download \
    --dest "$OUT_DIR" \
    --index-url "$INDEX_URL" \
    --only-binary=:all: \
    --python-version "$PY_VER" \
    --platform "$PLATFORM" \
    "${PKGS[@]}"

(cd "$OUT_DIR" && sha256sum *.whl > SHA256SUMS)
echo "Downloaded wheels to ${OUT_DIR}:"
ls -lh "$OUT_DIR"

if [[ -n "$SYNC_HOST" ]]; then
    ssh -o BatchMode=yes "$SYNC_HOST" "mkdir -p '$REMOTE_BASE/wheels'"
    rsync -az "$OUT_DIR/" "${SYNC_HOST}:${REMOTE_BASE}/wheels/"
    echo "Synced wheels to ${SYNC_HOST}:${REMOTE_BASE}/wheels/"
fi
