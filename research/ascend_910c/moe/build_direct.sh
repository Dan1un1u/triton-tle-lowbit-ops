#!/usr/bin/env bash
# Build the optional shared-weight and Decode link arms. No device reserved.
set -euo pipefail
umask 077
here=$(dirname "$(realpath -e "$0")")
source "$here/study_env.sh"
if [[ ! -d "$BUILD/next" ]]; then
    bash "$M/build_extra.sh"
fi
cmp "$BUILD/next/sources.json" "$M/sources.json"
test -s "$BUILD/next/mixed/index.json"
test -s "$BUILD/next/objects/objects.sha256"
# Use a fresh BUILD for any repeat. Never overwrite a registered result.
mkdir "$BUILD/direct"
bash "$M/build_columns.sh" "$HF" "$A" "$MOE_NZ_ROOT" 512 \
    --piped-store --bundle 16 --pair-tile reuse --weight-layout "$MOE_NZ_LAYOUT"
bash "$M/build_vector.sh" "$MOE_LINK_ROOT" small_peer
cmp "$MOE_NZ_ROOT/w512/restore.o" "$BUILD/next/mixed/w512/restore.o"
cp "$M/sources.json" "$BUILD/direct/sources.json"
echo "NZ_DOWN $MOE_NZ_ROOT"
echo "DECODE_LINK $MOE_LINK_ROOT"
