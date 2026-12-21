#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ITERATIONS=500
JSON_FLAG=""

for arg in "$@"; do
    case "$arg" in
        --smoke)
            ITERATIONS=50
            ;;
        --json)
            JSON_FLAG="--json"
            ;;
        *)
            ;;
    esac
done

cargo run --release -p ruttl-benchmarks -- --iterations "$ITERATIONS" ${JSON_FLAG}
