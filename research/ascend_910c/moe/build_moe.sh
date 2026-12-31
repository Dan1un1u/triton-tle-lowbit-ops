#!/usr/bin/env bash
# One build per overlay. Specify an optional list of vector/Cube source stems.
set -euo pipefail
umask 077
here=$(dirname "$(realpath -e "$0")")
source "$here/study_env.sh"
if [[ -e "$BUILD" ]]; then
    # A previous build_extra.sh may own next/. Only extend that exact private build.
    if [[ ! -f "$BUILD/next/sources.json" ]] || ! cmp -s "$M/sources.json" "$BUILD/next/sources.json" ||
       [[ -n "$(find "$BUILD" -mindepth 1 -maxdepth 1 ! -name next -print -quit)" ]]; then
        echo 'Use a fresh BUILD or a matching next-only directory' >&2
        exit 2
    fi
else
    mkdir "$BUILD"
fi
if ! (($#)); then
    set -- moe_expand moe_topk moe_pick moe_cube moe_dot moe_norm moe_qkv moe_activation
fi
bash "$M/build_vector.sh" "$BUILD/objects" "$@"
bash "$M/build_columns.sh" "$HF" "$A" "$BUILD/mixed" 2048 512 --bundle 16 --piped-store
cp "$M/sources.json" "$BUILD/sources.json"
echo "BUILD $BUILD"
