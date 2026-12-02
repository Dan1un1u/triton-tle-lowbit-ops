#!/usr/bin/env bash
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=tle-grouped-gemm-mte3-wide-build
source="$root/tle-grouped-gemm-wide-epilogue-seed"
direct="$root/tle-grouped-gemm-mte3-atomic-addresses"
test "$(cat "$direct/exit-status")" = 0
printf '%s  %s\n' de6d9f670c9762279cdf92422b8af333ec9514b58d6e9c311f4f85e46f63e6eb "$direct/direct.o" | sha256sum --strict -c --status
input="$root/$name-input"
output="$root/$name"
test "$(cat "$source/exit-status")" = 0
(cd "$source" && sha256sum --strict --quiet -c result-sha256.txt)
cmp -s "$source/lowered.o" "$source/grouped_live.npubin"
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
timeout --kill-after=10s 240s docker run --rm --pull=never --network none \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    -v "$input:/variant:ro" -v "$direct:/direct:ro" -v "$source:/lower:ro" -v "$output:/result" --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    sdk=/usr/local/Ascend/cann-9.0.0
    lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
    python3 /variant/lower_atomic.py
    cd /result
    for mode in wide; do
        definitions=()
        bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
            "${definitions[@]}" -emit-llvm -c /variant/atomic_store.cce -o "$mode.bc" >"$mode.cce.log" 2>&1
        "$sdk/tools/bishengir/bin/bishengir-compile" /result/atomic.mlir --target=Ascend910_9382 \
            --enable-hfusion-compile=false --enable-hivm-compile=false \
            --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
            "--link-aicore-bitcode=$lib" "--link-aicore-bitcode=/result/$mode.bc" \
            -o "/result/$mode" >"$mode.link.log" 2>&1
        test -s "$mode.o"
        ! grep -qi "error:" "$mode.link.log"
    done
    cp /direct/direct.o direct.o
    sha256sum atomic.mlir wide.bc wide.o direct.o > result-sha256.txt
' > "$output/worker.log" 2>&1
