#!/usr/bin/env bash
set -euo pipefail

bundle=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ $# != 1 && ( $# != 2 || "${2:-}" != --candidate ) ]]; then
    printf 'Usage: %s <output directory> [--candidate]\n' "$0" >&2
    exit 2
fi
mkdir -p -- "$1"
output=$(realpath -- "$1")
if [[ "$output" == "$bundle" || "$output" == "$bundle/"* ]]; then
    printf 'Choose a build directory outside the frozen replay bundle.\n' >&2
    exit 2
fi

root=/usr/local/Ascend/cann-9.0.0
set +u
source "$root/set_env.sh"
set -u
toolkit="$root/aarch64-linux/tikcpp/tikcfw"
asc="$root/aarch64-linux/ascendc/include/highlevel_api"
gmm="$root/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/grouped_matmul"

cd "$bundle/kernels"
for name in c8_fast_fixpipe c8_fixpipe_band; do
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
        --cce-auto-sync=off -Wno-deprecated-declarations \
        -I"$toolkit" -I"$toolkit/impl" -I"$toolkit/interface" -I"$asc" -I"$gmm" \
        -c "$name.cce" -o "$output/$name.o"
done
for name in swiglu_band swiglu_row_scale; do
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        -DFLAGOS_KEEP_PREACT_HALF=0 -c "$name.cce" -o "$output/$name.o"
done
bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
    -c tile32-tree.cce -o "$output/tile32-tree.o"

if [[ "${2:-}" == --candidate ]]; then
    printf 'Built five C8 candidate binaries in %s\n' "$output"
else
    for name in c8_fast_fixpipe c8_fixpipe_band swiglu_band swiglu_row_scale tile32-tree; do
        cmp "$name.o" "$output/$name.o"
    done
    printf 'Rebuilt all five binaries byte-for-byte in %s\n' "$output"
fi
