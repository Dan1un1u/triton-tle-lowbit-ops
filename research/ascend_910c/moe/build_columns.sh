#!/usr/bin/env bash
# CPU-only cross compilation in the pinned CANN image.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
base=$(realpath -e "$1")
fusion=$(realpath -e "$2")
mkdir "$3"
out=$(realpath -e "$3")
shift 3
if [[ $# == 0 ]]; then set -- 512 768 1024 2048; fi
python3 -B "$here/make_columns.py" "$base" "$fusion" "$out" "$@"
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --network none --runtime=runc --cpus 2 --pull=never \
  -v "$base:/base:ro" -v "$out:/out" --entrypoint /bin/bash "$image" -c '
set -eo pipefail
sdk=/usr/local/Ascend/cann-9.0.0
source "$sdk/set_env.sh"
lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
for d in /out/w*; do
    cd "$d"
    b=(bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec)
    "${b[@]}" -DREDUCE_MODE=4 -emit-llvm -c store.cce -o scaled.bc
    "${b[@]}" -c restore.cce -o restore.o
    extra=()
    if test -e nz.cce;then
        bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
            -emit-llvm -c nz.cce -o nz.bc
        extra+=("--link-aicore-bitcode=$PWD/nz.bc")
    fi
    "$sdk/tools/bishengir/bin/bishengir-compile" col.mlir --target=Ascend910_9382 \
        --enable-hfusion-compile=false --enable-hivm-compile=false \
        --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
        "--link-aicore-bitcode=$lib" "--link-aicore-bitcode=$PWD/scaled.bc" "${extra[@]}" \
        --link-aicore-bitcode=/base/half-fixpipe.bc -o "$PWD/scaled" > build.log 2>&1 || { tail -20 build.log;exit 1; }
    for o in scaled.mix_aic scaled.mix_aiv restore;do
        llvm-objdump -d "$o.o" > "$o.asm"
        test -s "$o.asm"
    done
    echo "$d"
    sha256sum scaled.o restore.o
done'
python3 -B "$here/make_columns.py" "$base" "$fusion" "$out" "$@" --finish
