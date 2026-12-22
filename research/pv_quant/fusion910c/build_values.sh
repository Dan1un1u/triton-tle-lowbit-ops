#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
out=$(realpath -e "$1")
test ! -e "$out/write_values.o"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
timeout --kill-after=10s 180s docker run --rm --runtime=runc --cpus 2 --pull=never --network none \
    --label flagos.project=qwen3-int8-2507 -v "$here:/src:ro" -v "$out:/dst" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        -c /src/write_values.cce -o /dst/write_values.o
    cd /dst
    sha256sum /src/write_values.cce write_values.o > value.sha256
    '
