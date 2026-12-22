#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
mkdir "$1"
cd "$1"
# C8 frozen compiler IR and Fixpipe remain bitwise identical.
printf '%s  %s\n' \
  4e4fb6a9d4082e397f8e6310b8a59a7f7a7e937be8e0f72ba5ce22cbc93b30e2 /base/half.mlir \
  2c58760255d388303c7904e0e91dee96b21d173ecb85c7b10a68a6f78bff842a /base/half-fixpipe.bc \
  b127adb4195bac02e7f48a2a8d750cb430c6bf3b21d80a3bfe6dc0ae5a610d1b /base/half.o | sha256sum -c --status
sdk=/usr/local/Ascend/cann-9.0.0
lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
cp "$src/route_store.cce" .
for mode in 1 2 3 4;do
    case "$mode" in 1) arm=tree;; 2) arm=pair;; 3) arm=fixed;; 4) arm=scaled;; esac
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        "-DREDUCE_MODE=$mode" -emit-llvm -c route_store.cce -o "$arm.bc"
    "$sdk/tools/bishengir/bin/bishengir-compile" /base/half.mlir --target=Ascend910_9382 \
        --enable-hfusion-compile=false --enable-hivm-compile=false \
        --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
        "--link-aicore-bitcode=$lib" "--link-aicore-bitcode=$PWD/$arm.bc" \
        "--link-aicore-bitcode=/base/half-fixpipe.bc" -o "$PWD/$arm" > "$arm.log" 2>&1
    test -s "$arm.o"
    ! grep -qi "error:" "$arm.log"
done
sha256sum route_store.cce tree.o pair.o fixed.o scaled.o|tee signatures
