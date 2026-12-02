#!/usr/bin/env bash
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
name=profile-32k-prefill-down-b-residency-build-v2
out="$root/$name"
in="$root/$name-input"
gemm32="$root/profile-32k-tle-down-32k-build-v1"
control="$root/profile-32k-down-column-major-build-v1"
test "$(cat "$gemm32/exit-status")" = 0 && test "$(cat "$control/exit-status")" = 0
(cd "$gemm32" && sha256sum --strict --quiet -c result-sha256.txt)
printf '%s  %s\n' 0e08324ebf7823c311fd8db5d5cb76a0ceb2fbe9b5371b4b0ed0343837523871 "$control/transposed.mlir" | sha256sum -c --status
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
    -v "$control:/control-build:ro" -v "$gemm32:/down32:ro" -v "$in:/variant:ro" -v "$out:/result" \
    --entrypoint /bin/bash "$image" -c '
    set -e
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    cd /result
    sdk=/usr/local/Ascend/cann-9.0.0
    lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
    python3 /variant/lower_down_b_residency.py /control-build/transposed.mlir /result
    for mode in bundle resident; do
        "$sdk/tools/bishengir/bin/bishengir-compile" "/result/$mode.mlir" --target=Ascend910_9382 \
            --enable-hfusion-compile=false --enable-hivm-compile=false \
            --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
            "--link-aicore-bitcode=$lib" "--link-aicore-bitcode=/down32/direct.bc" \
            -o "/result/$mode" > "$mode.link.log" 2>&1
        test -s "$mode.o"
        ! grep -qi "error:" "$mode.link.log"
    done
    sha256sum bundle.mlir resident.mlir bundle.o resident.o > result-sha256.txt
' > "$out/worker.log" 2>&1

