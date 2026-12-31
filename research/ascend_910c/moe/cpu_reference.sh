#!/usr/bin/env bash
# Isolated full 32K route audit on CPU. Do not pass the model directory.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
routes=$(realpath -e "$1")
dest=$(realpath -m "$2")
shift 2
[[ ! -e "$dest" && "$dest" == *.json && -d "$(dirname "$dest")" ]]
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --runtime=runc --network none --cpus 8 --pull=never \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=8 \
    -v "$here:/src:ro" -v "$routes:/routes:ro" -v "$(dirname "$dest"):/out" \
    --entrypoint /usr/bin/nice "$image" -n 15 python3 -B /src/prefill_reference.py /routes "/out/$(basename "$dest")" "$@"
