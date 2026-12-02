#!/usr/bin/env bash
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
name=profile-32k-down-column-major-build-v1
out="$root/$name"
in="$root/$name-input"
gemm16="$root/profile-32k-tle-down-16k-build-v1"
gemm32="$root/profile-32k-tle-down-32k-build-v1"
for prior in "$gemm16" "$gemm32"; do
    test "$(cat "$prior/exit-status")" = 0
    (cd "$prior" && sha256sum --strict --quiet -c result-sha256.txt)
done
sha256sum --strict --quiet -c <<PINS
8f3deb2c7f515fed024a50a4e41f21aa468ee9c866893f4643e22ceb9a8b789d  $gemm16/direct.o
b8d7536a231e5819552a4787c05e89225a25e9ea27af0dbd3022c5b9d280fd01  $gemm32/direct.o
PINS
cmp "$gemm16/atomic.mlir" "$gemm32/atomic.mlir"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
mkdir "$out"
cleanup() {
    local rc=$?
    if [[ -s "$out/container.cid" ]]; then
        docker stop --time 5 "$(cat "$out/container.cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$rc" > "$out/exit-status"
}
trap cleanup EXIT
timeout --kill-after=10s 120s docker run --rm --runtime=runc --pull=never --network none \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$out/container.cid" \
    -v "$gemm16:/down16:ro" -v "$gemm32:/down32:ro" -v "$in:/variant:ro" -v "$out:/result" \
    --entrypoint /bin/bash "$image" -c '
    set -e
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    cd /result
    sdk=/usr/local/Ascend/cann-9.0.0
    lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
    python3 /variant/lower_down_column_major.py /down16/atomic.mlir transposed.mlir
    for size in 16 32; do
        "$sdk/tools/bishengir/bin/bishengir-compile" /result/transposed.mlir --target=Ascend910_9382 \
            --enable-hfusion-compile=false --enable-hivm-compile=false \
            --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
            "--link-aicore-bitcode=$lib" "--link-aicore-bitcode=/down$size/direct.bc" \
            -o "/result/column-$size" > "$size.link.log" 2>&1
        test -s "column-$size.o"
        ! cmp -s "column-$size.o" "/down$size/direct.o"
        ! grep -qi "error:" "$size.link.log"
    done
    sha256sum transposed.mlir column-16.o column-32.o > result-sha256.txt
' > "$out/worker.log" 2>&1

