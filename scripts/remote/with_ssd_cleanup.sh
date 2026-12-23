#!/usr/bin/env bash
set -euo pipefail

# Run a command with an ephemeral, trap-cleaned Mooncake SSD pool directory.
#
# Environment variables (all configurable, no hardcoded user paths required):
#   TOKENCAKE_SSD_PREFIX   Prefix for ephemeral SSD pool dir (required or via --ssd-prefix)
#   TOKENCAKE_TMP_BASE     Base dir for persistent-filesystem TMPDIR (default: <ssd-prefix>/.tmp)
#   TOKENCAKE_LEMON_MOUNT  Optional lemon mountpoint to check/mount before creating dirs
#
# Usage: with_ssd_cleanup.sh [--ssd-prefix PREFIX] <run_name> <cmd> [args...]

SSD_PREFIX="${TOKENCAKE_SSD_PREFIX:-}"
if [[ "${1:-}" == "--ssd-prefix" ]]; then
    SSD_PREFIX="$2"
    shift 2
fi

if [[ $# -lt 2 || -z "$SSD_PREFIX" ]]; then
    echo "Usage: $0 [--ssd-prefix PREFIX] <run_name> <cmd> [args...]" >&2
    exit 2
fi

run_name=$1
shift
if [[ ! "$run_name" =~ ^[a-zA-Z0-9._-]+$ ]]; then
    echo "Invalid run_name: $run_name" >&2
    exit 2
fi

if command -v lemon >/dev/null 2>&1 && [[ -n "${TOKENCAKE_LEMON_MOUNT:-}" ]]; then
    mountpoint -q "$TOKENCAKE_LEMON_MOUNT" || lemon mount
fi

SSD_TMP="${SSD_PREFIX}${run_name}_$$"
TMP_BASE="${TOKENCAKE_TMP_BASE:-}"
MY_TMPDIR=""
if [[ -n "$TMP_BASE" ]]; then
    MY_TMPDIR="${TMP_BASE}/.tmp_${run_name}_$$"
    mkdir -p -m 0700 "$MY_TMPDIR"
    export TMPDIR="$MY_TMPDIR"
fi

export TOKENCAKE_SSD_TMP_DIR="$SSD_TMP"
export TOKENCAKE_SSD_CACHE_DISCARD_ROOT="$SSD_TMP"
export TOKENCAKE_SSD_ALLOWED_PREFIX="${TOKENCAKE_SSD_ALLOWED_PREFIX:-$SSD_PREFIX}"
mkdir -p -m 0700 "$SSD_TMP"

cleanup() {
    local rc=$?
    set +e
    if [[ -n "${SSD_TMP:-}" && "$SSD_TMP" == "${SSD_PREFIX}"* && -e "$SSD_TMP" ]]; then
        echo "[with_ssd_cleanup] Removing $SSD_TMP" >&2
        rm -rf -- "$SSD_TMP"
    fi
    if [[ -n "${SSD_TMP:-}" && -e "$SSD_TMP" ]]; then
        echo "[with_ssd_cleanup] ERROR: leftover SSD dir $SSD_TMP" >&2
        rc=1
    fi
    if [[ -n "${MY_TMPDIR:-}" && -e "$MY_TMPDIR" ]]; then
        rm -rf -- "$MY_TMPDIR"
    fi
    exit "$rc"
}
trap cleanup EXIT INT TERM HUP

"$@"
