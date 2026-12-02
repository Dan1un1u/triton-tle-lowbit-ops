#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=qk-prefill-resident-all-valid-build
input="$root/$name-input"
wide="$root/qk-prefill-resident-wide-build"
test "$(cat "$wide/exit-status")" = 0
(cd "$wide" && sha256sum --strict --quiet -c result-sha256.txt)
output="$root/$name"
basis="$root/qk-prefill-in-core-epilogue-masks-tile"
ordered="$root/qk-prefill-kv-head-dispatch"
balanced="$root/qk-prefill-balanced-kv-dispatch"
for prior in "$basis" "$ordered" "$balanced"; do
    test "$(cat "$prior/exit-status")" = 0
done
sha256sum --strict --quiet -c <<CHECK_BASIS
cfeff417d420e29fc2db8d4cb0608dfaa8bdafe8a739583cd9b09720a7a77005  $basis/epilogue-tile-report.json
CHECK_BASIS
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
mkdir "$output"
trap 'printf "%s\n" "$?" > "$output/exit-status"' EXIT

timeout --kill-after=10s 160s docker run --rm --pull=never --network none \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" \
    -v "$basis:/basis:ro" -v "$input:/variant:ro" -v "$output:/result" \
    -v "$wide:/wide:ro" \
    -v "$root/qk-prefill-k-scale-staged:/staged:ro" \
    -v "$root/qk-prefill-scale-slot-reuse:/scale-pair:ro" \
    -v "$root/qk-prefill-unitflag-v3:/unitflag:ro" \
    -v "$root/qk-prefill-causal-pair-v2:/causal:ro" \
    -v "$root/qk-prefill-query-direct-tile-v2:/query:ro" \
    -v "$root/qk-prefill-qscale-direct-tile:/scale-direct:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    sdk=/usr/local/Ascend/cann-9.0.0
    lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
    python3 /variant/lower_all_valid.py /wide /result
    for dtype in fp16 bf16; do
        "$sdk/tools/bishengir/bin/bishengir-compile" "/result/wide-$dtype.mlir" --target=Ascend910_9382 \
            --enable-hfusion-compile=false --enable-hivm-compile=false \
            --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
            "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/staged/deq_k_scale.bc \
            --link-aicore-bitcode=/scale-pair/odd_scale_slot.bc --link-aicore-bitcode=/unitflag/qk_layout.bc \
            --link-aicore-bitcode=/causal/causal_mask.bc --link-aicore-bitcode=/query/load_query.bc \
            --link-aicore-bitcode=/scale-direct/gather_qscale.bc "--link-aicore-bitcode=/basis/epilogue-$dtype.bc" \
            -o "/result/wide-$dtype" >"/result/wide-$dtype.log" 2>&1
        ! grep -qi "error:" "/result/wide-$dtype.log"
        test -s "/result/wide-$dtype.o"
    done
    cd /result
    sha256sum wide-*.mlir wide-*.o > result-sha256.txt
' > "$output/worker.log" 2>&1
