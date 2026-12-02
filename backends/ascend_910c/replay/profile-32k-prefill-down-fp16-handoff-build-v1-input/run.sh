#!/usr/bin/env bash
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
name=profile-32k-prefill-down-fp16-handoff-build-v1
out="$root/$name"
in="$root/$name-input"
gemm32="$root/profile-32k-tle-down-32k-build-v1"
control="$root/profile-32k-prefill-down-b-residency-build-v2"
test "$(cat "$gemm32/exit-status")" = 0 && test "$(cat "$control/exit-status")" = 0
(cd "$gemm32" && sha256sum --strict --quiet -c result-sha256.txt)
printf '%s  %s\n' f27ba4bd5b57ab4053cf7557c889336ea1e7655f0185ae43bd8d9d5520000210 "$control/resident.mlir" | sha256sum -c --status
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
    python3 /variant/lower_down_fp16_handoff.py /control-build/resident.mlir /result/half.mlir
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
        -emit-llvm -c /variant/down_deq_f16.cce -o /result/half-fixpipe.bc
    "$sdk/tools/bishengir/bin/bishengir-compile" /result/half.mlir --target=Ascend910_9382 \
        --enable-hfusion-compile=false --enable-hivm-compile=false \
        --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
        "--link-aicore-bitcode=$lib" "--link-aicore-bitcode=/down32/direct.bc" \
        "--link-aicore-bitcode=/result/half-fixpipe.bc" -o /result/half > half.link.log 2>&1
    test -s /result/half.o
    ! grep -qi "error:" half.link.log
    sha256sum half.mlir half-fixpipe.bc half.o > result-sha256.txt
' > "$out/worker.log" 2>&1

