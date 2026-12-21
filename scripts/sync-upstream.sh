#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${ROOT_DIR}/upstream/rust-upstream.toml"

usage() {
    cat <<EOF
Usage: $(basename "$0") [--check | --status | --print-manifest]

Tracks the pinned upstream rust-lang/rust version for Ruttl compatibility
without vendoring the full upstream rust-lang/rust git tree.

Options:
  --status          Print pinned upstream version and local rustc version (default)
  --check           Verify local rustc meets minimum_supported_rustc
  --print-manifest  Print upstream/rust-upstream.toml
EOF
}

if [[ ! -f "$MANIFEST" ]]; then
    echo "error: upstream manifest not found at $MANIFEST" >&2
    exit 1
fi

parse_field() {
    local key="$1"
    grep -E "^${key}[[:space:]]*=" "$MANIFEST" | head -n1 | sed -E 's/^[^"]*"([^"]*)".*$/\1/'
}

TARGET_VERSION="$(parse_field target_version)"
MIN_VERSION="$(parse_field minimum_supported_rustc)"
UPSTREAM_REPO="$(parse_field repository)"
LOCAL_RUSTC="$(rustc --version 2>/dev/null || echo 'not-installed')"
LOCAL_VER="$(echo "$LOCAL_RUSTC" | awk '{print $2}')"

MODE="${1:---status}"

case "$MODE" in
    --help|-h)
        usage
        ;;
    --print-manifest)
        cat "$MANIFEST"
        ;;
    --status)
        echo "Ruttl Upstream Rust Tracking"
        echo "  Upstream repo    : ${UPSTREAM_REPO}"
        echo "  Pinned target    : ${TARGET_VERSION}"
        echo "  Minimum rustc    : ${MIN_VERSION}"
        echo "  Local rustc      : ${LOCAL_RUSTC}"
        ;;
    --check)
        if [[ -z "$LOCAL_VER" || "$LOCAL_RUSTC" == "not-installed" ]]; then
            echo "error: rustc is not installed in PATH" >&2
            exit 1
        fi
        # Compare semantic versions using sort -V
        LOWEST="$(printf '%s\n%s\n' "$MIN_VERSION" "$LOCAL_VER" | sort -V | head -n1)"
        if [[ "$LOWEST" != "$MIN_VERSION" ]]; then
            echo "error: local rustc ${LOCAL_VER} is older than minimum supported ${MIN_VERSION}" >&2
            exit 1
        fi
        echo "ok: local rustc ${LOCAL_VER} satisfies Ruttl minimum ${MIN_VERSION} (pinned target: ${TARGET_VERSION})"
        ;;
    *)
        echo "error: unknown option: $MODE" >&2
        usage >&2
        exit 2
        ;;
esac
