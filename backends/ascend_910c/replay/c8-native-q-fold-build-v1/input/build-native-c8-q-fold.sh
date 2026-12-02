#!/usr/bin/env bash
set -euo pipefail

root=$(realpath -- "$1")
output=$(realpath -- "$2")
project=/data/flagos-qwen3-int8-2507
test -f "$project/.flagos-qwen3-int8"
[[ "$output" == "$root"/c8-native-q-fold-build-* ]]
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
timeout --kill-after=15s 180s docker run --rm --runtime=runc --cpus 2 --pull=never --network none \
  --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$output")" \
  -v "$output/input:/source:ro" -v "$output:/result" --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        -c /source/native_c8_q_fold.cce -o /result/native-c8-q-fold.o
    cd /result
    sha256sum native-c8-q-fold.o > result-sha256.txt
  '
