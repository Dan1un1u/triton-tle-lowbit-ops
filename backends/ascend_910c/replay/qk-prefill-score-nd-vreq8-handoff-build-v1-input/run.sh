#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=qk-prefill-score-nd-vreq8-handoff-build-v1
input="$root/$name-input"
output="$root/$name"
active="$root/qk-prefill-resident-v-bf16-epilogue-build"
test "$(cat "$active/exit-status")" = 0
(cd "$active" && sha256sum --strict --quiet -c result-sha256.txt)
sha256sum --strict --quiet -c <<HASHES
7fee74a339c956dbf3deaaead1f7d55b7a2f932a9e5584b458741dc247e2bdcb  $active/wide-bf16.mlir
64e007f7f6eee51cc9726e2909c75cde75ba500634dd7e6f99b2ca528587bbd4  $active/wide-bf16.o
HASHES
physical="$root/qk-prefill-physical-v-nz-build-v3"
test "$(cat "$physical/exit-status")" = 0
(cd "$physical" && sha256sum --strict --quiet -c result-sha256.txt)
accepted="$root/qk-prefill-score-nd-shared-scale-build-v1"
test "$(cat "$accepted/exit-status")" = 0
sha256sum --strict --quiet -c <<HASHES
0f7ebec099b0872a531f842a76acb5f5e396c0074d5c1b9206d204fa5dc3ea31  $accepted/probability_nz.mlir
07de363cd058edaeb6a9526e476bba0a8831a9dea55d2e07a8b0002159a684b1  $accepted/probability_nz.o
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

timeout --kill-after=12s 180s docker run --runtime=runc --rm --pull=never --network none     --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid"     -v "$input:/variant:ro" -v "$output:/result" -v "$active:/active:ro" -v "$accepted:/accepted:ro" -v "$physical:/physical:ro"     -v "$root/qk-prefill-k-scale-staged:/staged:ro"     -v "$root/qk-prefill-scale-slot-reuse:/scale-pair:ro"     -v "$root/qk-prefill-unitflag-v3:/unitflag:ro"     -v "$root/qk-prefill-causal-pair-v2:/causal:ro"     -v "$root/qk-prefill-query-direct-tile-v2:/query:ro"     -v "$root/qk-prefill-qscale-direct-tile:/scale-direct:ro"     --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    sdk=/usr/local/Ascend/cann-9.0.0
    lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
    variant=probability_nz
    python3 /variant/prepare_qk_score_int8_handoff.py lower /accepted/probability_nz.mlir "/result/$variant.mlir"
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube         -emit-llvm -c /variant/score_cube.cce -o /result/score_cube.bc
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec         -emit-llvm -c /variant/score_vector.cce -o /result/score_vector.bc
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
        -DFLAGOS_CUBE=1 -emit-llvm -c /variant/probability_nz_v3.cce -o /result/load_probability_nz.bc
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        -emit-llvm -c /variant/probability_nz_v3.cce -o /result/store_probability_nz.bc
    "$sdk/tools/bishengir/bin/bishengir-compile" "/result/$variant.mlir" --target=Ascend910_9382 \
        --enable-hfusion-compile=false --enable-hivm-compile=false \
        --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
        "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/staged/deq_k_scale.bc \
        --link-aicore-bitcode=/scale-pair/odd_scale_slot.bc --link-aicore-bitcode=/unitflag/qk_layout.bc \
        --link-aicore-bitcode=/causal/causal_mask.bc --link-aicore-bitcode=/query/load_query.bc \
        --link-aicore-bitcode=/scale-direct/gather_qscale.bc --link-aicore-bitcode=/active/epilogue-bf16.bc \
        --link-aicore-bitcode=/active/write_pv.bc --link-aicore-bitcode=/physical/load_value.bc \
        --link-aicore-bitcode=/result/load_probability_nz.bc --link-aicore-bitcode=/result/store_probability_nz.bc \
        --link-aicore-bitcode=/result/score_cube.bc --link-aicore-bitcode=/result/score_vector.bc \
        -o "/result/$variant" >"/result/$variant.log" 2>&1
    test -s "/result/$variant.o"
    ! cmp -s "/result/$variant.o" /accepted/probability_nz.o
    ! grep -qi "error:" "/result/$variant.log"
    cd /result
    sha256sum "$variant.mlir" "$variant.o" load_probability_nz.bc store_probability_nz.bc score_cube.bc score_vector.bc > result-sha256.txt
' > "$output/worker.log" 2>&1
