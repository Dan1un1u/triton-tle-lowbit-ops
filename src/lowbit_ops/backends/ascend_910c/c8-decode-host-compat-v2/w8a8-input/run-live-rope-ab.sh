#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
output=$(realpath -- "$2")
project=/data/flagos-qwen3-int8-2507
test -f "$project/.flagos-qwen3-int8"
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
[[ "$output" == "$root"/c8-live-native-rope-* ]]
prior="$root/profile-32k-c8-prefill-source-v4"
test "$(cat "$prior/exit-status")" = 0
test "$(cat "$prior/paired/arm-exit-status")" = 0
base="$prior-input"
input="$output/input"
cp -n "$base/"*.py "$base/"*.txt "$base/expected.json" "$base/run.sh" "$input/"
python3 "$input/prepare_live_rope.py" "$input" "$(basename "$output")"
bash -n "$input/run.sh"
bash "$input/run.sh" "$root"
