#!/usr/bin/env bash
set -euo pipefail

sdk=/usr/local/Ascend/cann-9.0.0
source "$sdk/set_env.sh"
export PYTHONPATH="/candidate:/variant:/check:/diag:/trace-carried:/trace-base:/layout:/timing:/paired-proof:/baseline:/control:/opt/flagos-flagtree"

sha256sum -c --status <<'CHECKSUMS'
f0739bda2fbc26dab73133896a9992c23f0c098e8c30baee42c45cc86f8f2b77  /staged/folded_k_scale.mlir
785b7f4ca653d97e20360253bba758bdef1cb41d619cb77aa0eb16ec7c60cdb0  /staged/staged_k_scale.o
2263e1503e4be195855f2082b9160f9ab22a78eed60aeda1de6693431b556999  /staged/deq_k_scale.bc
ca2413e850b16d8eb6cea1fe8c3ab7fa4393ef72ae8a07439a813a7add3bb88c  /staged/tile_inputs.pt
CHECKSUMS
cp /staged/tile_inputs.pt /result/tile_inputs.pt
python3 /variant/link_unitflag.py /staged/folded_k_scale.mlir /result
bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
    -emit-llvm -c /variant/qk_layout.cce -o /result/qk_layout.bc >/result/qk_layout.log 2>&1

lib=$(PYTHONPATH=/opt/flagos-flagtree python3 -c 'from triton.backends.ascend.compiler import get_libdevice; print(get_libdevice())' | tail -n 1)
test -f "$lib"
for arm in row-major unitflag; do
    "$sdk/tools/bishengir/bin/bishengir-compile" "/result/$arm.mlir" --target=Ascend910_9382 \
        --enable-hfusion-compile=false --enable-hivm-compile=false \
        --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
        "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/staged/deq_k_scale.bc \
        --link-aicore-bitcode=/result/qk_layout.bc -o "/result/$arm" >"/result/$arm.build.log" 2>&1
    test -s "/result/$arm.o"
    if grep -qE 'ld\.lld: error:|error: Failed to' "/result/$arm.build.log"; then
        tail -n 20 "/result/$arm.build.log" >&2
        exit 1
    fi
    sha256sum "/result/$arm.o"
done

for arm in staged row-major unitflag; do
    mkdir "/result/$arm"
    timeout --kill-after=8s 125s msprof op simulator --soc-version=Ascend910_9382 --core-id=0 \
        --launch-count=1 --kernel-name=token_prefill_carried --output="/result/$arm/simulation" \
        --application="python3 -u /variant/verify_unitflag.py replay $arm" >"/result/$arm/simulation.log" 2>&1
done

python3 -u /variant/verify_unitflag.py trace
timeout --kill-after=10s 80s python3 -u /variant/verify_unitflag.py native
