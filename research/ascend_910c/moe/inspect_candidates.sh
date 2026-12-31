#!/usr/bin/env bash
# Host-only inspection, no NPU or project credentials in this container.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
obj=$(realpath -e "$1")
mkdir "$2"
out=$(realpath -e "$2")
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --runtime=runc --network none --pull never --cpus 2 \
    -v "$here:/src:ro" -v "$obj:/obj:ro" -v "$out:/out" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    cd /out
    python3 -B /src/inspect_ir.py --objects /obj
'
