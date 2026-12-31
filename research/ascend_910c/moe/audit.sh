#!/usr/bin/env bash
# No NPU visible. The tensors and outputs are scoped to this experiment.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
routes=$(realpath -e "$1")
replay=$(realpath -e "$2")
test ! -e "$replay/reference.json"
shift 2
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --network none --runtime=runc --cpus=4 --pull=never \
    -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$here:/src:ro" -v "$routes:/routes:ro" -v "$replay:/replay" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    exec python3 /src/reference.py /routes /replay /replay/reference.json "$@"
    ' bash "$@"
