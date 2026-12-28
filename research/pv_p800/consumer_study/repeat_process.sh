#!/usr/bin/env bash
# Each model instance must be prepared from scratch. No tracing or overlapping jobs.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo "usage: $0 NEW_DIRECTORY" >&2; exit 2; }
dst=$(realpath -m "$1")
: "${P800_DEVICE:?}" "${P800_UUID:?}" "${P800_MODEL_DIR:?}" "${P800_TAIL_FIXTURES:?}" "${P800_FLAGTREE_DIR:?}"
c=$(cd "$(dirname "$0")" && pwd)
cd "$c/../../.."
[[ "$dst/" != "$PWD/"* && ! -e "$dst" && ! -L "$dst" ]]
mkdir -p "$dst"
export P800_TIMEOUT_SECONDS=14400
variants=(prefix-live-local prefix-live-local0 prefix-live-local0 prefix-live-local)
for j in "${!variants[@]}"; do
    cfg=${variants[$j]}
    echo "PROCESS_REPLAY $j $cfg"
    for action in prepare fixed; do
        python3 -B "$c/../replay_case.py" "$cfg" "$dst/$j" "$action"
    done
    test -s "$dst/$j/fixed.json"
done
