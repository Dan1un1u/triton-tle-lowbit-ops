#!/usr/bin/env bash
set -euo pipefail

root=$(realpath -- "$1")
output=$(realpath -- "$2")
project=/data/flagos-qwen3-int8-2507
test -f "$project/.flagos-qwen3-int8"
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
[[ "$output" == "$root"/c8-rope-native-vector-build-* ]]
image=local/flagos-qwen3-int8:ascend-flagtree-2507
expected=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$expected"
ref="$root/c8-rope-native-vector-export-v3"
test "$(cat "$ref/driver.status")" = 0
pin=94f216a43596688976745312eca5073b731b1278b993b679628cd45d10d167f0
printf '%s  %s\n' "$pin" "$ref/vendor-rope-allocated.mlir" | sha256sum --strict --quiet -c -

timeout --kill-after=15s 240s docker run --rm --runtime=runc --cpus 2 --pull=never --network none \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$output")" \
    -e FLAGOS_ROPE_INPUT_HASH="$pin" \
    -v "$output:/result" -v "$output/input:/probe:ro" -v "$ref:/reference:ro" \
    --entrypoint /bin/bash "$image" -c '
        set -eo pipefail
        source /usr/local/Ascend/cann-9.0.0/set_env.sh
        sdk=/usr/local/Ascend/cann-9.0.0
        compiler="$sdk/tools/bishengir/bin/bishengir-compile"
        lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
        bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
          -emit-llvm -c /probe/native_rope_writeback.cce -o /result/rope-writeback.bc
        sed "s/@split_qkv_rmsnorm_rope_kernel(/@flagos_norm_rope_relinked(/" \
          /reference/vendor-rope-allocated.mlir > /result/rope-control.mlir
        for mode in control q qk; do
            out="/result/rope-$mode"
            if [[ "$mode" != control ]]; then
                python3 /probe/lower_rope_native.py "$mode" /reference/vendor-rope-allocated.mlir \
                  "$FLAGOS_ROPE_INPUT_HASH" "$out.mlir"
            fi
            "$compiler" "$out.mlir" --target=Ascend910_9382 \
                --enable-hfusion-compile=false --enable-hivm-compile=false \
                --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
                "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/result/rope-writeback.bc \
                -o "$out" >"$out.log" 2>&1
            test -s "$out.o"
            ! grep -qi "error:" "$out.log"
            printf "FLAGOS_ROPE_NATIVE_BUILT %s\n" "$mode"
        done
        cd /result
        sha256sum rope-control.mlir rope-control.o rope-q.mlir rope-q.o \
          rope-qk.mlir rope-qk.o rope-writeback.bc > result-sha256.txt
    '
