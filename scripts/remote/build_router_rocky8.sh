#!/usr/bin/env bash
set -euo pipefail

# Build sgl-router against Rocky Linux 8 (glibc 2.28 / libstdc++ GLIBCXX_3.4.25)
# so the resulting binary runs cleanly on PKU-IC (Rocky Linux 8.9).
#
# All paths are configurable via environment variables or CLI flags:
#   --repo-root DIR     Path to sglang-note checkout (default: script's ../..)
#   --image NAME        Docker builder image (default: tokencache-router-builder:rocky8)
#   --target-dir DIR    Cargo target dir (default: <repo-root>/sgl-router/target/rocky8)
#   --profile NAME      Cargo profile: release | debug (default: release)
#   --out PATH          Optional destination to copy the built binary
#   --toolchain NAME    Rustup toolchain override (default: stable)
#   --max-glibc VER     Fail if binary requires GLIBC newer than VER (default: 2.28)
#   --offline           Pass --offline to cargo

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
IMAGE="${ROUTER_BUILDER_IMAGE:-tokencache-router-builder:rocky8}"
TARGET_DIR="${ROUTER_TARGET_DIR:-}"
PROFILE="${ROUTER_CARGO_PROFILE:-release}"
OUT_BIN="${ROUTER_OUT_BIN:-}"
TOOLCHAIN="${RUSTUP_TOOLCHAIN:-stable}"
MAX_GLIBC="${ROUTER_MAX_GLIBC:-2.28}"
OFFLINE_FLAG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo-root) REPO_ROOT="$2"; shift 2 ;;
        --image) IMAGE="$2"; shift 2 ;;
        --target-dir) TARGET_DIR="$2"; shift 2 ;;
        --profile) PROFILE="$2"; shift 2 ;;
        --out) OUT_BIN="$2"; shift 2 ;;
        --toolchain) TOOLCHAIN="$2"; shift 2 ;;
        --max-glibc) MAX_GLIBC="$2"; shift 2 ;;
        --offline) OFFLINE_FLAG="--offline"; shift ;;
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

REPO_ROOT="$(cd -- "$REPO_ROOT" && pwd)"
TARGET_DIR="${TARGET_DIR:-${REPO_ROOT}/sgl-router/target/rocky8}"
RUSTUP_HOME="${RUSTUP_HOME:-${HOME}/.rustup}"
CARGO_HOME="${CARGO_HOME:-${HOME}/.cargo}"
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

mkdir -p "$TARGET_DIR" "$CARGO_HOME"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Building Docker image ${IMAGE} (Rocky Linux 8, glibc 2.28)..." >&2
    docker build -t "$IMAGE" - <<'DF'
FROM rockylinux:8
RUN sed -e 's|^mirrorlist=|#mirrorlist=|g' \
        -e 's|^#baseurl=http://dl.rockylinux.org/\$contentdir|baseurl=https://mirrors.aliyun.com/rockylinux|g' \
        -i.bak /etc/yum.repos.d/Rocky-*.repo \
    && dnf install -y --setopt=install_weak_deps=False \
        gcc gcc-c++ make cmake git which findutils diffutils \
    && dnf clean all
ENV PATH="/cargo/bin:${PATH}"
DF
fi

CARGO_ARGS=(build --bin sgl-router --locked)
if [[ "$PROFILE" == "release" ]]; then
    CARGO_ARGS+=(--release)
fi
if [[ -n "$OFFLINE_FLAG" ]]; then
    CARGO_ARGS+=("$OFFLINE_FLAG")
fi

# Mount the entire repo root so path deps (../rust/sglang-processor, ../rust/sglang-api-types) resolve.
docker run --rm \
    --user "${HOST_UID}:${HOST_GID}" \
    -v "${REPO_ROOT}:/work" \
    -v "${TARGET_DIR}:/target" \
    -v "${RUSTUP_HOME}:/rustup:ro" \
    -v "${CARGO_HOME}:/cargo" \
    -e "RUSTUP_HOME=/rustup" \
    -e "CARGO_HOME=/cargo" \
    -e "RUSTUP_TOOLCHAIN=${TOOLCHAIN}" \
    -e "CARGO_TARGET_DIR=/target" \
    -w /work/sgl-router \
    "$IMAGE" \
    cargo "${CARGO_ARGS[@]}"

BUILT_BIN="${TARGET_DIR}/${PROFILE}/sgl-router"
test -x "$BUILT_BIN"

# Verify glibc ABI ceiling against target host.
MAX_FOUND="$(objdump -T "$BUILT_BIN" | grep -oE 'GLIBC_[0-9.]+' | sed 's/GLIBC_//' | sort -uV | tail -n 1 || true)"
echo "Built: ${BUILT_BIN}"
echo "Max GLIBC required: ${MAX_FOUND:-none} (limit: ${MAX_GLIBC})"
if [[ -n "$MAX_FOUND" ]]; then
    HIGHER="$(printf '%s\n%s\n' "$MAX_GLIBC" "$MAX_FOUND" | sort -uV | tail -n 1)"
    if [[ "$HIGHER" != "$MAX_GLIBC" ]]; then
        echo "ERROR: binary requires GLIBC_${MAX_FOUND} > GLIBC_${MAX_GLIBC}" >&2
        exit 1
    fi
fi
sha256sum "$BUILT_BIN"

if [[ -n "$OUT_BIN" ]]; then
    mkdir -p "$(dirname -- "$OUT_BIN")"
    cp -f "$BUILT_BIN" "$OUT_BIN"
    chmod +x "$OUT_BIN"
    echo "Copied to: ${OUT_BIN}"
fi
