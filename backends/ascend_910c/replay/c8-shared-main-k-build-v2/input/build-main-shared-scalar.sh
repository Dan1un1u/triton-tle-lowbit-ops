#!/usr/bin/env bash
set -euo pipefail

root=$(realpath -- "$1")
output=$(realpath -- "$2")
project=/data/flagos-qwen3-int8-2507
test -f "$project/.flagos-qwen3-int8"
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
[[ "$output" == "$root"/c8-shared-main-k-build-* ]]
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
f16="$root/qk-prefill-score-nd-shared-scale-build-v1"
s8="$root/qk-prefill-score-nd-vreq8-handoff-build-v1"
for base in "$f16" "$s8"; do
    test "$(cat "$base/exit-status")" = 0
    (cd "$base" && sha256sum --strict --quiet -c result-sha256.txt)
done

timeout --kill-after=15s 330s docker run --rm --runtime=runc --cpus 2 --pull=never --network none \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$output")" \
    -v "$output/input:/variant:ro" -v "$output:/result" -v "$f16:/f16:ro" -v "$s8:/s8:ro" \
    -v "$root/qk-prefill-k-scale-staged:/staged:ro" -v "$root/qk-prefill-scale-slot-reuse:/scale-pair:ro" \
    -v "$root/qk-prefill-unitflag-v3:/unitflag:ro" -v "$root/qk-prefill-causal-pair-v2:/causal:ro" \
    -v "$root/qk-prefill-query-direct-tile-v2:/query:ro" -v "$root/qk-prefill-qscale-direct-tile:/scale-direct:ro" \
    -v "$root/qk-prefill-resident-v-bf16-epilogue-build:/active:ro" \
    -v "$root/qk-prefill-physical-v-nz-build-v3:/physical:ro" \
    --entrypoint /bin/bash "$image" -c '
        set -eo pipefail
        source /usr/local/Ascend/cann-9.0.0/set_env.sh
        sdk=/usr/local/Ascend/cann-9.0.0
        lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
        bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
            -emit-llvm -c /variant/load_shared_c8_key.cce -o /result/load_shared_c8_key.bc
        bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
            -emit-llvm -c /variant/shared_fixpipe_scalar.cce -o /result/shared_fixpipe_scalar.bc
        for mode in f16 s8; do
            out="/result/shared-$mode"
            python3 /variant/lower_shared_scalar.py "$mode" "/$mode/probability_nz.mlir" "$out.mlir"
            extra=()
            if [[ "$mode" == s8 ]]; then
                extra+=(--link-aicore-bitcode=/s8/score_cube.bc --link-aicore-bitcode=/s8/score_vector.bc)
            fi
            "$sdk/tools/bishengir/bin/bishengir-compile" "$out.mlir" --target=Ascend910_9382 \
                --enable-hfusion-compile=false --enable-hivm-compile=false \
                --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
                "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/staged/deq_k_scale.bc \
                --link-aicore-bitcode=/scale-pair/odd_scale_slot.bc --link-aicore-bitcode=/unitflag/qk_layout.bc \
                --link-aicore-bitcode=/causal/causal_mask.bc --link-aicore-bitcode=/query/load_query.bc \
                --link-aicore-bitcode=/scale-direct/gather_qscale.bc --link-aicore-bitcode=/active/epilogue-bf16.bc \
                --link-aicore-bitcode=/active/write_pv.bc --link-aicore-bitcode=/physical/load_value.bc \
                "--link-aicore-bitcode=/$mode/load_probability_nz.bc" "--link-aicore-bitcode=/$mode/store_probability_nz.bc" \
                --link-aicore-bitcode=/result/load_shared_c8_key.bc --link-aicore-bitcode=/result/shared_fixpipe_scalar.bc "${extra[@]}" \
                -o "$out" >"$out.log" 2>&1
            test -s "$out.o"
            ! grep -qi "error:" "$out.log"
        done
        cd /result
        sha256sum shared-f16.mlir shared-f16.o shared-s8.mlir shared-s8.o load_shared_c8_key.bc shared_fixpipe_scalar.bc > result-sha256.txt
    '
