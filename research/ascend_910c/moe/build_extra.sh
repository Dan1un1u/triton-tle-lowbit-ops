#!/usr/bin/env bash
# Build the two additional Prefill optimizations and the standalone restore probe.
# Can share BUILD with build_moe.sh, but will never reuse or replace a next/ build.
set -euo pipefail
umask 077
here=$(dirname "$(realpath -e "$0")")
source "$here/study_env.sh"
if [[ -e "$BUILD" ]]; then
    if [[ ! -f "$BUILD/sources.json" ]] || ! cmp -s "$M/sources.json" "$BUILD/sources.json"; then
        echo 'Use a fresh BUILD or the matching build_moe.sh directory' >&2
        exit 2
    fi
else
    mkdir "$BUILD"
fi
next="$BUILD/next"
mkdir "$next"
extra=()
if [[ "${MOE_BUILD_READ:-0}" == 1 ]]; then extra+=(moe_read);fi
if [[ "${MOE_BUILD_PLANE:-0}" == 1 ]]; then extra+=(moe_reclaim);fi
bash "$M/build_vector.sh" "$next/objects" moe_expand moe_topk moe_pick moe_cube \
    moe_dot moe_norm moe_qkv moe_activation moe_fold moe_restore "${extra[@]}"
bash "$M/build_columns.sh" "$HF" "$A" "$next/mixed" 512 --piped-store --bundle 16 --pair-tile reuse
cp "$M/sources.json" "$next/sources.json"
echo "BUILD $next"
