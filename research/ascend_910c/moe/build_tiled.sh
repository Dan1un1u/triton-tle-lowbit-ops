#!/usr/bin/env bash
# Optional, coupled Prefill ABI. Reuse the direct build and add one producer
# and one consumer. The container is CPU only and never receives model inputs.
set -euo pipefail
umask 077
here=$(dirname "$(realpath -e "$0")")
source "$here/study_env.sh"
case "${1:-tileskeep}" in
    tiles|tileskeep) mode=${1:-tileskeep};;
    *) echo "expected tiles or tileskeep" >&2;exit 2;;
esac
test "$MOE_NZ_LAYOUT" = nz-bulk
cmp "$M/sources.json" "$BUILD/direct/sources.json"
out="$BUILD/$mode"
bash "$M/build_columns.sh" "$HF" "$A" "$out" 512 --piped-store \
    --bundle 16 --pair-tile reuse --weight-layout nz-bulk --load-mode "$mode"
cmp "$MOE_NZ_ROOT/w512/restore.o" "$out/w512/restore.o"
mkdir "$out/vector"
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --network none --runtime=runc --cpus 1 --pull=never \
    -v "$M:/m:ro" -v "$out/vector:/out" --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    cd /out
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    python3 -B /m/blocked.py blocked.cce
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec -c blocked.cce -o blocked.o
    sha256sum blocked.cce blocked.o /m/blocked.py /m/moe_activation.cce > objects.sha256
    cat objects.sha256'
echo "TILED_DOWN $out"
