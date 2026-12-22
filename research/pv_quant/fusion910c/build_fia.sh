#!/bin/bash
# Execute only in the pinned 910C image with the project source read-only.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
: "$1"
root=$(python3 -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
incs=$(python3 -c 'import sysconfig;print(sysconfig.get_paths()["include"])')
cxx11=$(python3 -c 'import torch;print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
g++ -std=c++17 -shared -fPIC -O2 -fvisibility=hidden -D_GLIBCXX_USE_CXX11_ABI="$cxx11" \
    -I"$incs" -I"$root/torch/include" -I"$root/torch/include/torch/csrc/api/include" \
    -I"$root/torch_npu/include" "$src/fia_bind.cpp" -o "$1/pv_fia.so" \
    -L"$root/torch/lib" -L"$root/torch_npu/lib" -lc10 -ltorch_cpu -ltorch_python -ltorch_npu
sha256sum "$src/fia_bind.cpp" > "$1/source.sha256"
PYTHONPATH="$1:$PYTHONPATH" python3 -c 'import torch,torch_npu,pv_fia; print(pv_fia.Plan)'
