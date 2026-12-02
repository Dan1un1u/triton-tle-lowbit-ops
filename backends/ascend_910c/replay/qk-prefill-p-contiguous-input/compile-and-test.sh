#!/usr/bin/env bash
set -euo pipefail
sdk=/usr/local/Ascend/cann-9.0.0
compiler="$sdk/tools/bishengir/bin/bishengir-compile"
source "$sdk/set_env.sh"
export PYTHONPATH="/candidate:/variant:/check:/diag:/trace-carried:/trace-base:/layout:/timing:/paired-proof:/baseline:/control:/opt/flagos-flagtree"

sha256sum -c --status <<'CHECKSUMS'
7b98ceee4d0d1bb0e2e070621cc41f11f5759356c427b24ec52e9cee51d1d30e  /page-ready-bin/per-page.o
2a4bac47e26bb9fa57609475312acfc79669e6aae1c27a38d9cf3c6637a33d40  /precision/half_mul.o
6d27bdfcd223315977a0d525fae647296d35101a4f2dfd9607263c03fef07d90  /unit/qk_layout.bc
2263e1503e4be195855f2082b9160f9ab22a78eed60aeda1de6693431b556999  /staged/deq_k_scale.bc
ca2413e850b16d8eb6cea1fe8c3ab7fa4393ef72ae8a07439a813a7add3bb88c  /staged/tile_inputs.pt
CHECKSUMS
cp /staged/tile_inputs.pt /result/tile_inputs.pt
lib=$(PYTHONPATH=/opt/flagos-flagtree python3 -c 'from triton.backends.ascend.compiler import get_libdevice; print(get_libdevice())' | tail -n 1)
test -f "$lib"
python3 /p-contiguous/lower_contiguous.py /page-ready-bin/per-page.mlir /result/contiguous.mlir
"$compiler" /result/contiguous.mlir --target=Ascend910_9382 \
    --enable-hfusion-compile=false --enable-hivm-compile=false \
    --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
    "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/staged/deq_k_scale.bc \
    --link-aicore-bitcode=/unit/qk_layout.bc -o /result/contiguous >/result/contiguous.build.log 2>&1
test -s /result/contiguous.o
sha256sum /result/contiguous.o
timeout --kill-after=10s 110s python3 -u /p-contiguous/verify_contiguous.py native
for arm in strided contiguous; do
    mkdir "/result/$arm"
    timeout --kill-after=8s 140s msprof op simulator --soc-version=Ascend910_9382 --core-id=0 \
        --launch-count=1 --kernel-name=token_prefill_carried --output="/result/$arm/simulation" \
        --application="python3 -u /p-contiguous/verify_contiguous.py replay $arm" >"/result/$arm/simulation.log" 2>&1
done
python3 -u /p-contiguous/verify_contiguous.py trace
