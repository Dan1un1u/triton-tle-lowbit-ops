#!/bin/bash
set -euo pipefail
project=$(cd -- "$(dirname -- "$(realpath -- "$0")")/.." && pwd -P)
history="$project/reports/quant-attention-resume-Jt8gkS"
[[ $project == /data/flagos-qwen3-int8-2507 && -f "$project/.flagos-qwen3-int8" && -d "$history" ]]
umask 077
r=$(mktemp -d "$project/reports/quant-attention-resume-migration-XXXXXX")
printf 'replay=%s\n' "$r"
attention=c8-tail-score-replay-v1
bf16=c8-decode-host-reference-v1
w8a8=c8-decode-host-compat-v2
for dependency in "$history"/*; do
  name=$(basename -- "$dependency")
  case "$name" in
    "$attention"|"$bf16"|"$w8a8") continue ;;
  esac
  ln -s -- "$dependency" "$r/$name"
done
mkdir -- "$r/$attention" "$r/$bf16" "$r/$w8a8" "$r/$w8a8/w8a8"
ln -s -- "$history/$attention/input" "$r/$attention/input"
ln -s -- "$history/$bf16/bf16-input" "$r/$bf16/bf16-input"
ln -s -- "$history/$bf16/trajectory" "$r/$bf16/trajectory"
ln -s -- "$history/$w8a8/trajectory" "$r/$w8a8/trajectory"
cp -a --reflink=auto -- "$history/$w8a8/w8a8-input" "$r/$w8a8/"
# Keep the original 12-round timing loop and use the archived fix for the diagnostic RPC.
cp --remove-destination -- \
  "$history/c8-decode-host-compat-v3/w8a8-input/decode_host_compat.py" \
  "$r/$w8a8/w8a8-input/decode_host_compat.py"
cmp -s -- "$r/$bf16/trajectory/trajectory.json" "$r/$w8a8/trajectory/trajectory.json"
all_status=0
stage() {
  local label=$1 status=0
  shift
  printf '[%s] start %s\n' "$(date -Is)" "$label"
  "$@" >"$r/$label.log" 2>&1 || status=$?
  printf '%s\n' "$status" >"$r/$label.status"
  printf '[%s] done %s status=%s\n' "$(date -Is)" "$label" "$status"
  if (( status != 0 )); then all_status=1; tail -n 12 "$r/$label.log"; fi
}
stage attention bash "$r/$attention/input/run-replay.sh" "$r"
stage bf16 env FLAGOS_FIXED_PHASE=after FLAGOS_FIXED_ACCESS=ro bash "$r/$bf16/bf16-input/run.sh" "$r"
stage w8a8 bash "$r/$w8a8/w8a8-input/run.sh" "$r"
printf '%s\n' "$all_status" >"$r/replay.status"
exit "$all_status"
