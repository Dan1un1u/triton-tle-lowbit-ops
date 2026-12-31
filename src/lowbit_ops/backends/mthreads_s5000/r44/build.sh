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
    if [[ "$mode" =~ ^(tail|clean|epi[0-9]*|fp[0-9]+)-g[0-9]+x[0-9]+$ ]]; then
        root=${FLAGOS_S5000_ROOT:-/data/flagos-qwen3-s5000}
        source_pack="$root/baselines/qwen3-30b-s5000-20261206/native-packs/reproducible-prefill-all-boundaries.tar.gz"
        tar xzf "$source_pack" -C "$dst" --strip-components=2 native/tail/mixed_mainloop.hpp
        python3 research/s5000_pv/boundary.py "$dst" "${mode#*-}" "${mode%%-*}"
    else
        python3 research/s5000_pv/generate.py "$dst" "$mode"
    fi
    bash "$h" build "$dst" >"$dst/build.log" 2>&1 || { head -45 "$dst/build.log"; exit 1; }
    echo "built $mode"
done
