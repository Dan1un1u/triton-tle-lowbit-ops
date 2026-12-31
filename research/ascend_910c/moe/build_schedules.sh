#!/usr/bin/env bash
# Extra non-default schedules. Recompile from the same checked-out package.
set -euo pipefail
umask 077
here=$(dirname "$(realpath -e "$0")")
source "$here/study_env.sh"
if [[ "$MOE_NZ_LAYOUT" != nz-bulk ]]; then
    echo 'A four-panel stage requires the NZ bulk layout' >&2
    exit 2
fi
if [[ ! -d "$BUILD/direct" ]]; then
    bash "$M/build_direct.sh"
fi
cmp "$BUILD/direct/sources.json" "$M/sources.json"
dest="$BUILD/schedules"
test ! -e "$dest"
bash "$M/build_columns.sh" "$HF" "$A" "$dest" 512 1024 \
    --piped-store --bundle 16 --pair-tile reuse --weight-layout nz-bulk --wide-output
cmp "$MOE_NZ_ROOT/w512/scaled.o" "$dest/w512/scaled.o"
cmp "$MOE_NZ_ROOT/w512/restore.o" "$dest/w1024/restore.o"
echo "POLICIES $dest"
