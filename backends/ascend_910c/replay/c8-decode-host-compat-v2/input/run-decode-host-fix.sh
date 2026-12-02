#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -- "$1")
output=$(realpath -- "$2")
project=/data/flagos-qwen3-int8-2507
test -f "$project/.flagos-qwen3-int8"
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
[[ "$output" == "$root"/c8-decode-host-compat-* ]]
test "$(cat "$root/c8-decode-regression-trace-v1/driver.status")" = 0
test "$(cat "$root/c8-fixed-decode-verify-v1/driver.status")" = 0
printf '%s  %s\n' \
    475bd2567e4330fc28b4ff09b540500aa7f83cdda554b4c5a2ee3cfe4cd6a217 "$root/c8-decode-regression-trace-v1/report.json" \
    567c1f34b654bd2138bc4136782c6d81168720a075038c487bf110cfe5a22d03 "$root/c8-fixed-decode-verify-v1/report.json" \
    | sha256sum --strict --quiet -c -
npu-smi info -m | awk '
    $1==1 && $2==0 && $3==2 {first=1; print $1,$2,$3}
    $1==1 && $2==1 && $3==3 {second=1; print $1,$2,$3}
    END {exit !(first && second)}
' > "$output/board-dies.txt"
input="$output/input"
python3 "$input/prepare_decode_host_fix.py" "$root" "$output"
bash -n "$output/w8a8-input/run.sh"
bash "$output/w8a8-input/run.sh" "$root"
python3 "$input/audit_decode_host_fix.py" "$root" "$output"
