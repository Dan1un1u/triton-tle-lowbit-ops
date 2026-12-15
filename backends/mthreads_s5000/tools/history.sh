#!/usr/bin/env bash
set -euo pipefail
tools=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$tools/../../..")
root=${FLAGOS_S5000_ROOT:-/data/flagos-qwen3-s5000}
frozen="$root/baselines/qwen3-30b-s5000-20261206"
image=sha256:7a76a0dcb8cecfb3d7b2e3de6a6ccc7483375098241541f4fa0a1ded1db6b52d
work=$(realpath -m "$2")
case "$1" in
prepare)
    mkdir -p "$(dirname "$work")"
    mkdir "$work"
    pack="$frozen/native-packs/history-cached-anchor-repro.tar.gz"
    echo "d8ca724c0cb52318786c51a6291d5349c28eb441e52f2ff66766accc3713b7b3  $pack" | sha256sum -c -
    tar -xzf "$pack" -C "$work" --strip-components=2 ./native/w8a8.mu ./native/{mixed_mainloop,mate_sqmma_wait,fmha_collective_softmax}.hpp
    ;;
build)
    vendor=${S5000_MUTLASS:-$frozen/history-mutlass}
    test -f "$vendor/include/mutlass/device_kernel.h"
    (cd "$vendor" && sha256sum -c "$tools/history-headers.sha256")
    docker run --rm --pull=never --network none -v "$work:/work" -v "$vendor:/vendor:ro" -w /work \
      --entrypoint /bin/bash "$image" -lc '
      set -eu
      mcc -DFLAGOS_QUERY_TILE=32 -DFLAGOS_SCORE_LOG2=1 -DFLAGOS_HEAD_K_SCALE=1 -DFLAGOS_TIGHT_CAUSAL=1 \
      -DFLAGOS_SPLIT_KV_LOAD=1 -DFLAGOS_KEEP_K_UNTIL_P_WRITTEN=1 -DFLAGOS_TILE_ORDER=2 -DFLAGOS_KV_TILE=64 \
      -DFLAGOS_WARP_UNIFORM_REBASE=1 -DFLAGOS_VALUE_STAGES=2 -DFLAGOS_ATTENTION_PART=1 -DFLAGOS_PROBABILITY_BARRIER=1 \
      -DFLAGOS_KEY_STAGES=2 -DFLAGOS_HISTORY_Q_FACTOR=2 -Ddevice_kernel=history_q160_cached_anchor \
      -DFLAGOS_HISTORY_CACHE_ANCHOR=1 -DFLAGOS_SQUADS=5 --offload-arch=mp_31 -std=c++17 -fPIC -shared -O3 \
      -I/vendor/include -I/vendor/experimental/fmha w8a8.mu -o candidate.so -lmusart'
    python3 "$tools/history_build.py" "$work"
    ;;
tail)
    gpu=$3
    [[ "$gpu" =~ ^[0-7]$ ]]
    mthreads-gmi -i "$gpu" -cf | grep -E "^$gpu[[:space:]]+MTT S5000.*[|]0%[[:space:]]+0MiB" || exit 75
    fixture="$root/reports/official-v028-prefill-fixtures-1796414322/prefill-kv32768-layer47.pt"
    test -s "$fixture"
    docker run --rm --pull=never --network none --runtime=mthreads --shm-size=6g \
      -e MTHREADS_VISIBLE_DEVICES="$gpu" -e MTHREADS_DRIVER_CAPABILITIES=compute,utility -e MUSA_VISIBLE_DEVICES=0 \
      -e PYTHONPATH=/flagtree:/repo -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/work/cache \
      -v "$frozen/overlay:/flagtree:ro" -v "$fixture:/input.pt:ro" -v "$repo:/repo:ro" -v "$work:/work" \
      -w /repo --entrypoint python3 "$image" -u /repo/backends/mthreads_s5000/tools/history_tail.py "$gpu"
    ;;
*) echo "Usage: $0 prepare|build|tail WORK [GPU]" >&2; exit 2 ;;
esac
