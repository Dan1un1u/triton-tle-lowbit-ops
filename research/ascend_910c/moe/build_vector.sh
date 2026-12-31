#!/usr/bin/env bash
# Compile only new device kernels. The container is not allowed to see a die.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
mkdir "$1"
result=$(realpath -e "$1")
shift
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --network none --runtime=runc --cpus 3 --pull=never \
  -v "$here:/src:ro" -v "$result:/result" --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    cd /result
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    for name in "$@"; do
        [[ "$name" =~ ^[a-z0-9_]+$ ]]
        unit=vec
        if [[ "$name" == "moe_dot" || "$name" == "moe_cube" || "$name" == "moe_gemv" || "$name" == "moe_read" ]]; then unit=cube; fi
        opts=(-x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-$unit)
        bisheng "${opts[@]}" -c "/src/$name.cce" -o "$name.o"
        bisheng "${opts[@]}" -emit-llvm -c "/src/$name.cce" -o "$name.bc"
        sha256sum "$name.o" "$name.bc" "/src/$name.cce"
    done > /result/objects.sha256
    cat /result/objects.sha256
' bash "$@"
