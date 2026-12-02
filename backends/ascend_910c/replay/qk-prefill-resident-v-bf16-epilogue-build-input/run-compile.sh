#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=qk-prefill-resident-v-bf16-epilogue-build
input="$root/$name-input"
output="$root/$name"
wide="$root/qk-prefill-resident-all-valid-build"
epilogue="$root/qk-prefill-bf16-guard52-build"
physical="$root/qk-prefill-physical-v-nz-build-v3"
test "$(cat "$physical/exit-status")" = 0
(cd "$physical" && sha256sum --strict --quiet -c result-sha256.txt)
test "$(cat "$wide/exit-status")" = 0
test "$(cat "$epilogue/exit-status")" = 0
(cd "$wide" && sha256sum --strict --quiet -c result-sha256.txt)
(cd "$epilogue" && sha256sum --strict --quiet -c result-sha256.txt)
sha256sum --strict --quiet -c <<HASHES
36a7b7b7a59f951f237bdf5e8f1f4c10b5cdbed4be1938ed9ea62ec3bd7f0baa  $wide/wide-bf16.mlir
561a272eeec009a25cb4e7c198f662a52db1768b99396ddff9f9c0b20c7980c3  $wide/wide-bf16.o
cb18395d239d6d6fa42fea430aaa811cbe0dea78aa99ec16582e089cc5e2b97d  $epilogue/prefill_epilogue.cce
25d380088c62d4d945e6f92464f6dd772c60b54bfb198f3931c9b0753b69dca6  $epilogue/wide-bf16.o
HASHES
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
mkdir "$output"
cleanup() {
    local status=$?
    if [[ -s "$output/container.cid" ]]; then
        docker stop --time 8 "$(cat "$output/container.cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" > "$output/exit-status"
}
trap cleanup EXIT

timeout --kill-after=12s 180s docker run --rm --pull=never --network none     --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid"     -v "$input:/variant:ro" -v "$output:/result" -v "$wide:/wide:ro"     -v "$epilogue:/guard52:ro" -v "$physical:/physical:ro"     -v "$root/qk-prefill-k-scale-staged:/staged:ro"     -v "$root/qk-prefill-scale-slot-reuse:/scale-pair:ro"     -v "$root/qk-prefill-unitflag-v3:/unitflag:ro"     -v "$root/qk-prefill-causal-pair-v2:/causal:ro"     -v "$root/qk-prefill-query-direct-tile-v2:/query:ro"     -v "$root/qk-prefill-qscale-direct-tile:/scale-direct:ro"     --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    sdk=/usr/local/Ascend/cann-9.0.0
    lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
    python3 /variant/lower_pv_writeback.py
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
        -emit-llvm -c /variant/write_pv.cce -o /result/write_pv.bc >/result/cube-cce.log 2>&1
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec -DFLAGOS_BF16=1 \
        -emit-llvm -c /result/prefill_epilogue.cce -o /result/epilogue-bf16.bc >/result/bf16-cce.log 2>&1
    "$sdk/tools/bishengir/bin/bishengir-compile" /result/wide-bf16.mlir --target=Ascend910_9382 \
        --enable-hfusion-compile=false --enable-hivm-compile=false \
        --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
        "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/staged/deq_k_scale.bc \
        --link-aicore-bitcode=/scale-pair/odd_scale_slot.bc --link-aicore-bitcode=/unitflag/qk_layout.bc \
        --link-aicore-bitcode=/causal/causal_mask.bc --link-aicore-bitcode=/query/load_query.bc \
        --link-aicore-bitcode=/scale-direct/gather_qscale.bc --link-aicore-bitcode=/result/epilogue-bf16.bc \
        --link-aicore-bitcode=/result/write_pv.bc --link-aicore-bitcode=/physical/load_value.bc \
        -o /result/wide-bf16 >/result/wide-bf16.log 2>&1
    test -s /result/wide-bf16.o
    ! cmp -s /result/wide-bf16.o /wide/wide-bf16.o
    ! grep -qi "error:" /result/wide-bf16.log
    cd /result
    sha256sum prefill_epilogue.cce epilogue-bf16.bc write_pv.bc wide-bf16.mlir wide-bf16.o > result-sha256.txt
' > "$output/worker.log" 2>&1
