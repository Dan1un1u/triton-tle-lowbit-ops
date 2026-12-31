#!/usr/bin/env bash
# Private MoE studies only. Run replay.sh reproduce once before the first experiment.
set -euo pipefail
umask 077
: "${P:?read-only bound template}" "${BOARD:?select one free physical board}" "${R:?reproduction directory}"
dir=$(dirname "$(realpath "$0")")
F="$R/src/research/pv_quant/fusion910c"
export PYTHONDONTWRITEBYTECODE=1 ORBIT_TEMPLATE_BOARD
ORBIT_TEMPLATE_BOARD=$(cut -d: -f1 "$P/board")
unset PYTHONOPTIMIZE
test -s "$R/paired.json"
test -s "$R/graph68.json"
panel=$(dirname "$(awk '/^RESULT / {print $2}' "$R/graph68.log")")
test -f "$panel/input/var1.o"
python3 -B "$dir/orbit_board.py" "$BOARD"
root=$(python3 -B "$dir/prepare_moe.py" --template "$(cat "$P/prepare_bound_timing.path")" \
    --board "$BOARD" --attention "$panel/input/var1.o" --fusion "$F" "$@")
echo "STAGED $root"
model="$root/c8-decode-host-compat-v2"
bash "$model/w8a8-input/run.sh" "$root"
test -s "$model/w8a8/paired/c8-result.json"
python3 -B "$dir/check_model.py" "$model/w8a8/paired/c8-result.json" > "$model/moe-verified.json"
echo "RESULT $model/w8a8/paired/c8-result.json"
echo "VERIFIED $model/moe-verified.json"
