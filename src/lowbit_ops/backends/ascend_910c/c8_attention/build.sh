#!/usr/bin/env bash
# Run in the pinned CANN container with a read-only source snapshot.
set -eo pipefail
source /usr/local/Ascend/cann-9.0.0/set_env.sh
set -u
cd /result
links=(--link-aicore-bitcode=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc)
compile() {
    local arch=$1 src=$2 name=$3
    shift 3
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only "--cce-aicore-arch=dav-c220-$arch" \
        "$@" -emit-llvm -c "/source/kernels/$src.cce" -o "$name.bc"
    links+=("--link-aicore-bitcode=/result/$name.bc")
}

# Retain the frozen link order, including the legacy scale helpers for byte identity.
compile cube deq_k_scale deq_k_scale
compile cube odd_scale_slot odd_scale_slot
compile cube qk_layout qk_layout
compile vec causal_mask causal_mask
compile cube load_query load_query
compile vec gather_qscale gather_qscale
compile vec prefill_epilogue epilogue-bf16 -DFLAGOS_BF16=1
compile cube write_pv write_pv
compile cube load_value load_value
compile cube probability_nz_v3 load_probability_nz -DFLAGOS_CUBE=1
compile vec probability_nz_v3 store_probability_nz
compile cube load_shared_c8_key load_shared_c8_key
compile cube shared_fixpipe_scalar shared_fixpipe_scalar
compile cube score_cube score_cube
compile vec score_vector score_vector

/usr/local/Ascend/cann-9.0.0/tools/bishengir/bin/bishengir-compile /source/kernels/shared-s8.mlir \
    --target=Ascend910_9382 --enable-hfusion-compile=false --enable-hivm-compile=false \
    --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
    "${links[@]}" -o /result/shared-s8
test -s shared-s8.o
sha256sum shared-s8.o
