#!/usr/bin/env bash
# Compare compiled .o to the measured versions before reporting LLVM intrinsics.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
src=$(realpath -e "$1")
hf=$(realpath -e "$2")
columns=$(realpath -e "$3")
vectors=$(realpath -e "$4")
mkdir "$5"
out=$(realpath -e "$5")
docker run --rm --runtime=runc --network none --cpus 3 --pull never \
  -v "$src:/src:ro" -v "$here:/code:ro" -v "$out:/ir" -v "$hf:/down:ro" \
  -v "$columns:/cols:ro" -v "$vectors:/vec:ro" -v "$B:/live:ro" -v "$J/prefill-fixpipe:/gate:ro" \
  --entrypoint /bin/bash sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a -c '
set -eo pipefail
root=/usr/local/Ascend/cann-9.0.0
source "$root/set_env.sh"
k=/src/backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/kernels
f=/src/research/pv_quant/fusion910c
toolkit="$root/aarch64-linux/tikcpp/tikcfw"
asc="$root/aarch64-linux/ascendc/include/highlevel_api"
gmm="$root/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/grouped_matmul"
cd /ir
python3 -B "$f/gate_variants.py" "$k/swiglu_band.cce" /ir
c=(bisheng -x cce -std=c++17 -O2 --cce-aicore-only)
a=("${c[@]}" --cce-aicore-arch=dav-c220-cube --cce-auto-sync=off -Wno-deprecated-declarations
   -I"$toolkit" -I"$toolkit/impl" -I"$toolkit/interface" -I"$asc" -I"$gmm")
b=("${c[@]}" --cce-aicore-arch=dav-c220-vec -DFLAGOS_KEEP_PREACT_HALF=0)
"${a[@]}" -c "$k/c8_fixpipe_band.cce" -o cube.o
cmp cube.o /gate/c8_fixpipe_band.o
"${a[@]}" -emit-llvm -c "$k/c8_fixpipe_band.cce" -o cube.bc
"${b[@]}" -c div.cce -o div.o
cmp div.o /live/div.o
"${b[@]}" -emit-llvm -c div.cce -o div.bc
cmp /cols/w2048/scaled.o /live/route-scaled.o
cp /cols/w2048/scaled.bc /down/half-fixpipe.bc /vec/moe_expand.bc .
for f in cube.o div.o /cols/w2048/scaled.mix_aic.o /cols/w2048/scaled.mix_aiv.o /vec/moe_expand.o; do
    llvm-objdump -d "$f" > "$(basename "$f").listing"
done
python3 -B /code/inspect_ir.py'
