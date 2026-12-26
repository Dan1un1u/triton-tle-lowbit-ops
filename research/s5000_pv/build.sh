#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(realpath -m "$1")
shift
mkdir -p "$out"
h=backends/mthreads_s5000/tools/history.sh
for mode in "$@"; do
    [[ "$mode" =~ ^[a-z0-9-]+$ ]]
    dst="$out/$mode"
    bash "$h" prepare "$dst"
    python3 research/s5000_pv/generate.py "$dst" "$mode"
    bash "$h" build "$dst" >"$dst/build.log" 2>&1 || { head -45 "$dst/build.log"; exit 1; }
    echo "built $mode"
done
