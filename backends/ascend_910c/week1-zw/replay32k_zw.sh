#!/bin/bash
# Week1: 在 NPU 4 (die 8,9) 上复跑 32K 整模对照。
#
# 改编自 $project/tools/replay-32k.sh。唯一的实质差别:
#   1. 三段的 input 目录全部 cp 而非 ln -s, 这样可以在副本里改卡号,
#      共享归档一个字节不动;
#   2. 副本里把物理板卡 1 (die 2,3) 换成板卡 4 (die 8,9)。
# 共享锁 $project/logs/ascend-baselines.lock 原样保留, 与别人的基线复跑互斥。
#
# 对共享目录的影响: 只在 $project/reports/ 下新建一个 mktemp 目录,
# 与原版 replay-32k.sh 行为一致。
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
history="$project/reports/quant-attention-resume-Jt8gkS"
[[ $project == /data/flagos-qwen3-int8-2507 && -f "$project/.flagos-qwen3-int8" && -d "$history" ]]
umask 077
r=$(mktemp -d "$project/reports/quant-attention-resume-zw-XXXXXX")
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
# 三段 input 全部复制 (原版前两个是 symlink), 以便改卡号而不触碰归档。
cp -a --reflink=auto -- "$history/$attention/input" "$r/$attention/"
cp -a --reflink=auto -- "$history/$bf16/bf16-input" "$r/$bf16/"
cp -a --reflink=auto -- "$history/$w8a8/w8a8-input" "$r/$w8a8/"
ln -s -- "$history/$bf16/trajectory" "$r/$bf16/trajectory"
ln -s -- "$history/$w8a8/trajectory" "$r/$w8a8/trajectory"
cp --remove-destination -- \
  "$history/c8-decode-host-compat-v3/w8a8-input/decode_host_compat.py" \
  "$r/$w8a8/w8a8-input/decode_host_compat.py"
cmp -s -- "$r/$bf16/trajectory/trajectory.json" "$r/$w8a8/trajectory/trajectory.json"

# 板卡 1 (die 2,3) -> 板卡 4 (die 8,9)
retarget() {
  local f=$1
  sed -i \
    -e 's/ASCEND_VISIBLE_DEVICES=2,3/ASCEND_VISIBLE_DEVICES=8,9/g' \
    -e 's/ASCEND_VISIBLE_DEVICES=2\b/ASCEND_VISIBLE_DEVICES=8/g' \
    -e 's/proc-mem -i 1 -c/proc-mem -i 4 -c/g' \
    -e 's/\$1==1 \&\& \$2==0 \&\& \$3==2/$1==4 \&\& $2==0 \&\& $3==8/g' \
    -- "$f"
  printf 'retargeted %s\n' "$f"
  grep -n 'ASCEND_VISIBLE_DEVICES\|proc-mem -i\|\$1==4' -- "$f" || true
}
retarget "$r/$attention/input/run-replay.sh"
retarget "$r/$bf16/bf16-input/run.sh"
retarget "$r/$w8a8/w8a8-input/run.sh"

all_status=0
stage() {
  local label=$1 status=0
  shift
  printf '[%s] start %s\n' "$(date -Is)" "$label"
  "$@" >"$r/$label.log" 2>&1 || status=$?
  printf '%s\n' "$status" >"$r/$label.status"
  printf '[%s] done %s status=%s\n' "$(date -Is)" "$label" "$status"
  if (( status != 0 )); then all_status=1; tail -n 20 "$r/$label.log"; fi
}
stage attention bash "$r/$attention/input/run-replay.sh" "$r"
stage bf16 env FLAGOS_FIXED_PHASE=after FLAGOS_FIXED_ACCESS=ro bash "$r/$bf16/bf16-input/run.sh" "$r"
stage w8a8 bash "$r/$w8a8/w8a8-input/run.sh" "$r"
printf '%s\n' "$all_status" >"$r/replay.status"
printf 'replay=%s status=%s\n' "$r" "$all_status"
exit "$all_status"
