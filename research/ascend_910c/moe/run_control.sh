#!/usr/bin/env bash
# Start each control in a fresh engine. Keep the full output on the server.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
arm=$1
shift
case "$arm" in
    bf16|w8a8) ;;
    *) echo "select bf16 or w8a8" >&2; exit 2 ;;
esac
python3 -B "$here/orbit_board.py" "$BOARD"
template=$(dirname "$(dirname "$(dirname "$(cat "$P/prepare_bound_timing.path")")")")
root=$(python3 -B "$here/prepare_control.py" "$template" "$R/src/research/pv_quant/fusion910c" \
       "$ASSETS" "$arm" --board "$BOARD" "$@")
echo "STAGED $root"
export FLAGOS_FIXED_PHASE=after FLAGOS_FIXED_ACCESS=ro
model="$root/c8-decode-host-reference-v1"
bash "$model/bf16-input/run.sh" "$root"
test -s "$model/bf16-after/default/bf16.json"
echo "RESULT $model/bf16-after/default/bf16.json"
