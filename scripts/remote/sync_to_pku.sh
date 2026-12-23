#!/usr/bin/env bash
set -euo pipefail

# Offline code, binary, config, and wheel sync from local workspace to remote GPU host (e.g. PKU-IC).
# NEVER triggers internet access on the remote host.
#
# Configurable via env vars or CLI flags:
#   --host HOST          SSH host alias (default: ${REMOTE_HOST:-PKU-IC})
#   --remote-base DIR    Remote workspace root (default: ${REMOTE_BASE:-/home/youweizhuo/lemon/workspace/TokenCache})
#   --lemon-mount DIR    Optional mountpoint to verify with `lemon status` (default: ${LEMON_MOUNT:-/home/youweizhuo/lemon})
#   --repo-root DIR      Local sglang-note repo root (default: script's ../..)
#   --sync-code          Sync python/sglang, scripts, and experiments/configs to <remote-base>/src/sglang-note
#   --router-bin PATH    Copy compiled sgl-router binary to <remote-base>/bin/sgl-router
#   --install-wheels     Install wheels from <remote-base>/wheels using --no-index --find-links
#   --remote-python PATH Remote Python interpreter for offline wheel install
#   --dry-run            Pass -n to rsync

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_HOST="${REMOTE_HOST:-PKU-IC}"
REMOTE_BASE="${REMOTE_BASE:-/home/youweizhuo/lemon/workspace/TokenCache}"
LEMON_MOUNT="${LEMON_MOUNT:-/home/youweizhuo/lemon}"
REMOTE_PYTHON="${REMOTE_PYTHON:-}"
DO_CODE=0
DO_WHEELS=0
ROUTER_BIN=""
DRY_RUN=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --host) REMOTE_HOST="$2"; shift 2 ;;
        --remote-base) REMOTE_BASE="$2"; shift 2 ;;
        --lemon-mount) LEMON_MOUNT="$2"; shift 2 ;;
        --repo-root) REPO_ROOT="$2"; shift 2 ;;
        --sync-code) DO_CODE=1; shift ;;
        --router-bin) ROUTER_BIN="$2"; shift 2 ;;
        --install-wheels) DO_WHEELS=1; shift ;;
        --remote-python) REMOTE_PYTHON="$2"; shift 2 ;;
        --dry-run) DRY_RUN="-n"; shift ;;
        -h|--help)
            sed -n '3,16p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$DO_CODE" -eq 0 && -z "$ROUTER_BIN" && "$DO_WHEELS" -eq 0 ]]; then
    echo "Nothing requested; pass --sync-code, --router-bin, and/or --install-wheels." >&2
    exit 2
fi

REPO_ROOT="$(cd -- "$REPO_ROOT" && pwd)"

echo "[sync] Checking remote mount and layout on ${REMOTE_HOST}:${REMOTE_BASE}..."
ssh -o BatchMode=yes "$REMOTE_HOST" bash -s -- "$LEMON_MOUNT" "$REMOTE_BASE" <<'EOF'
set -euo pipefail
mount_dir=$1
base=$2
if command -v lemon >/dev/null 2>&1 && [[ -n "$mount_dir" ]]; then
    lemon status >/dev/null
    mountpoint -q "$mount_dir" || lemon mount
fi
mkdir -p "$base"/{src,bin,configs,results,logs,datasets,wheels}
EOF

if [[ "$DO_CODE" -eq 1 ]]; then
    echo "[sync] Syncing sglang-note code/scripts/configs..."
    GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short=10 HEAD 2>/dev/null || echo unknown)"
    ssh -o BatchMode=yes "$REMOTE_HOST" "mkdir -p '$REMOTE_BASE/src/sglang-note/python'"
    rsync -az --delete $DRY_RUN \
        --exclude '__pycache__' --exclude '*.pyc' --exclude '.pytest_cache' \
        --exclude '.ruff_cache' --exclude '*.so' --exclude 'raw/' --exclude 'logs/' \
        "${REPO_ROOT}/python/sglang" \
        "${REMOTE_HOST}:${REMOTE_BASE}/src/sglang-note/python/"
    for rel in scripts experiments/configs benchmark; do
        if [[ -d "${REPO_ROOT}/${rel}" ]]; then
            ssh -o BatchMode=yes "$REMOTE_HOST" "mkdir -p '$REMOTE_BASE/src/sglang-note/${rel}'"
            rsync -az --delete $DRY_RUN \
                --exclude '__pycache__' --exclude '*.pyc' \
                "${REPO_ROOT}/${rel}/" \
                "${REMOTE_HOST}:${REMOTE_BASE}/src/sglang-note/${rel}/"
        fi
    done
    if [[ -z "$DRY_RUN" ]]; then
        ssh -o BatchMode=yes "$REMOTE_HOST" "printf '%s\n' '${GIT_SHA}' > '$REMOTE_BASE/src/sglang-note/COMMIT.txt'"
    fi
    echo "[sync] Code synced (commit=${GIT_SHA})."
fi

if [[ -n "$ROUTER_BIN" ]]; then
    test -x "$ROUTER_BIN"
    LOCAL_SHA="$(sha256sum "$ROUTER_BIN" | awk '{print $1}')"
    echo "[sync] Syncing sgl-router (${LOCAL_SHA:0:12})..."
    rsync -az $DRY_RUN "$ROUTER_BIN" "${REMOTE_HOST}:${REMOTE_BASE}/bin/sgl-router.tmp"
    if [[ -z "$DRY_RUN" ]]; then
        ssh -o BatchMode=yes "$REMOTE_HOST" bash -s -- "$REMOTE_BASE" "$LOCAL_SHA" <<'EOF'
set -euo pipefail
base=$1
expected=$2
actual=$(sha256sum "$base/bin/sgl-router.tmp" | awk '{print $1}')
if [[ "$actual" != "$expected" ]]; then
    rm -f "$base/bin/sgl-router.tmp"
    echo "SHA-256 mismatch: expected=$expected actual=$actual" >&2
    exit 1
fi
chmod +x "$base/bin/sgl-router.tmp"
mv -f "$base/bin/sgl-router.tmp" "$base/bin/sgl-router"
echo "[sync] Verified ${base}/bin/sgl-router (${actual:0:12})"
EOF
    fi
fi

if [[ "$DO_WHEELS" -eq 1 ]]; then
    if [[ -z "$REMOTE_PYTHON" ]]; then
        echo "ERROR: --install-wheels requires --remote-python PATH" >&2
        exit 2
    fi
    echo "[sync] Installing offline wheels from ${REMOTE_BASE}/wheels..."
    ssh -o BatchMode=yes "$REMOTE_HOST" bash -s -- "$REMOTE_BASE" "$REMOTE_PYTHON" <<'EOF'
set -euo pipefail
base=$1
py=$2
shopt -s nullglob
whls=("$base"/wheels/*.whl)
if [[ ${#whls[@]} -eq 0 ]]; then
    echo "[sync] No .whl files in $base/wheels; skipping."
    exit 0
fi
"$py" -m pip install --no-index --find-links="$base/wheels" --no-deps "${whls[@]}"
EOF
fi
