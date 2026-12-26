#!/usr/bin/env bash
# Inspect the tested image's resources and the same build's compiler intrinsics.
# mcc 5.2 does not expose text assembly here. Do not call LLVM IR a disassembly.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(realpath -m "$1")
shift
b=backends/mthreads_s5000
image=$(python3 -c 'import json; print(json.load(open("backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json"))["image"]["id"])')
root=${FLAGOS_S5000_ROOT:-/data/flagos-qwen3-s5000}
vendor="$root/baselines/qwen3-30b-s5000-20261206/history-mutlass"
mkdir -p "$out"
awk '/mcc -D/{x=1} x{print} /-lmusart/{exit}' "$b/tools/history.sh" |
  sed 's/-shared -O3/-O3 --cuda-device-only -emit-llvm -S/; s/-o candidate.so.*/-o \/tmp\/kernel.ll/' > "$out/check.sh"
for dir in "$@"; do
    dir=$(realpath "$dir")
    name=$(basename "$dir")
    docker run --rm --pull=never --network none -v "$dir:/work:ro" -v "$vendor:/vendor:ro" \
      -v "$out:/out" -v "$PWD/research/s5000_pv:/tools:ro" -w /work \
      --entrypoint bash "$image" -lc '
        set -eu
        objcopy --dump-section .mt_fatbin=/tmp/kernel.bin /work/candidate.so /tmp/unused
        clang-offload-bundler --unbundle --inputs=/tmp/kernel.bin --outputs=/tmp/kernel.o --targets=musa-mtgpu-mt-musa--mp_31 --type=o
        objcopy -I elf64-little --dump-section .note=/tmp/note.dat /tmp/kernel.o /tmp/unused
        bash /out/check.sh
        python3 /tools/ir.py >"/out/$1.json"
        cp /tmp/kernel.ll "/out/$1.ll"
      ' bash "$name"
done
