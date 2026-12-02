#!/usr/bin/env bash
set -euo pipefail
sdk=/usr/local/Ascend/cann-9.0.0
compiler="$sdk/tools/bishengir/bin/bishengir-compile"
source "$sdk/set_env.sh"
export PYTHONPATH="/candidate:/variant:/check:/diag:/trace-carried:/trace-base:/layout:/timing:/paired-proof:/baseline:/control:/opt/flagos-flagtree"

sha256sum -c --status <<'CHECKSUMS'
b8f3a5cfc5b4780a685cdf4a32085295152e2f0193507ff7cd96004b0f28cbb4  /early/narrow_hir.mlir
627c0173b6867b7b32ac7741b025fa53b52e00ba650e9c881f839f97fa1be06a  /early/narrow_linked.mlir
15ffbbdb8336f19ff260f016feb5b56c3a02881572fb166db458366c039aebf8  /unit/unitflag.mlir
7d1622ae6530fe94e3a4444664f0d2f7a72761fc4281a67416dd0600e5592ec3  /unit/unitflag.o
6d27bdfcd223315977a0d525fae647296d35101a4f2dfd9607263c03fef07d90  /unit/qk_layout.bc
2263e1503e4be195855f2082b9160f9ab22a78eed60aeda1de6693431b556999  /staged/deq_k_scale.bc
ca2413e850b16d8eb6cea1fe8c3ab7fa4393ef72ae8a07439a813a7add3bb88c  /staged/tile_inputs.pt
CHECKSUMS
cp /staged/tile_inputs.pt /result/tile_inputs.pt
lib=$(PYTHONPATH=/opt/flagos-flagtree python3 -c 'from triton.backends.ascend.compiler import get_libdevice; print(get_libdevice())' | tail -n 1)
test -f "$lib"
for arm in half_mul half_exp; do
    python3 /variant/lower_probability.py hir "$arm"
    "$compiler" "/result/${arm}_hir.mlir" --target=Ascend910_9382 \
        --enable-hfusion-compile=false --enable-hivm-compile=true \
        --enable-triton-kernel-compile=false --enable-auto-multi-buffer=false \
        --enable-auto-bind-sub-block=false --disable-auto-inject-block-sync=true \
        "--link-aicore-bitcode=$lib" --mlir-disable-threading \
        --mlir-print-ir-after=convert-hivm-to-std --mlir-print-ir-module-scope \
        -o "/result/${arm}_hir" >"/result/${arm}_hir.log" 2>&1
    test -s "/result/${arm}_hir.o"
    python3 /variant/lower_probability.py merge "$arm"
    "$compiler" "/result/$arm.mlir" --target=Ascend910_9382 \
        --enable-hfusion-compile=false --enable-hivm-compile=false \
        --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
        "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/staged/deq_k_scale.bc \
        --link-aicore-bitcode=/unit/qk_layout.bc -o "/result/$arm" >"/result/$arm.build.log" 2>&1
    test -s "/result/$arm.o"
    if grep -qE 'ld\.lld: error:|error: Failed to' "/result/$arm.build.log"; then
        tail -n 20 "/result/$arm.build.log" >&2
        exit 1
    fi
    sha256sum "/result/$arm.o"
done
timeout --kill-after=10s 85s python3 -u /variant/verify_probability.py native
for arm in unitflag half_mul half_exp; do
    mkdir "/result/$arm"
    timeout --kill-after=8s 125s msprof op simulator --soc-version=Ascend910_9382 --core-id=0 \
        --launch-count=1 --kernel-name=token_prefill_carried --output="/result/$arm/simulation" \
        --application="python3 -u /variant/verify_probability.py replay $arm" >"/result/$arm/simulation.log" 2>&1
done
python3 -u /variant/verify_probability.py trace
