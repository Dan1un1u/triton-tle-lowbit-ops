#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
output=$(realpath -- "$2")
project=/data/flagos-qwen3-int8-2507
test -f "$project/.flagos-qwen3-int8"
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
[[ "$output" == "$root"/c8-paged-int8-pv-build-* ]]
scalar="$root/c8-shared-main-k-build-v2"
test "$(cat "$scalar/driver.status")" = 0
(cd "$scalar" && sha256sum --strict --quiet -c result-sha256.txt)
image=local/flagos-qwen3-int8:ascend-flagtree-2507
test "$(docker image inspect --format '{{.Id}}' "$image")" = sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a

timeout --kill-after=15s 240s docker run --rm --runtime=runc --cpus 2 --pull=never --network none \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$output")" \
    -v "$output/input:/variant:ro" -v "$scalar:/scalar:ro" -v "$output:/result" \
    --entrypoint /bin/bash "$image" -c '
        set -eo pipefail
        source /usr/local/Ascend/cann-9.0.0/set_env.sh
        sdk=/usr/local/Ascend/cann-9.0.0
        python3 /variant/lower_c8_paged_int8_pv.py /scalar/shared-s8.mlir /result/paged-int8-pv.mlir
        switches=()
        artifacts=(paged-int8-pv.mlir paged-cube.bc paged-vector.bc paged-int8-pv.o)
        if [[ -f /variant/timing ]]; then
            switches=(-DFLAGOS_PAGED_TIMING=1)
            cp /variant/timing /result/timing-enabled
            artifacts+=(timing-enabled)
        fi
        for entry in cube vector; do
            arch=dav-c220-cube
            if [[ "$entry" == vector ]]; then arch=dav-c220-vec; fi
            bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch="$arch" \
                "${switches[@]}" -emit-llvm -c "/variant/c8_paged_int8_pv_$entry.cce" -o "/result/paged-$entry.bc"
        done
        "$sdk/tools/bishengir/bin/bishengir-compile" /result/paged-int8-pv.mlir --target=Ascend910_9382 \
            --enable-hfusion-compile=false --enable-hivm-compile=false \
            --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
            --link-aicore-bitcode=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc \
            --link-aicore-bitcode=/result/paged-cube.bc --link-aicore-bitcode=/result/paged-vector.bc \
            -o /result/paged-int8-pv > /result/paged-int8-pv.compile.log 2>&1
        cd /result
        test -s paged-int8-pv.o
        ! grep -qi "error:" paged-int8-pv.compile.log
        sha256sum "${artifacts[@]}" > result-sha256.txt
    '
