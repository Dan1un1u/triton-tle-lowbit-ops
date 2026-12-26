#!/usr/bin/env bash
# A separate 4-arm diagnostic, no changes to the formal timing directories.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
trial=${1:?new private study directory}
shards=${2:-0,1,2,3,4,5}
count=${3:-64}
: "${PV_CASES:?Use the checked 384-case T150 suite}"
umask 077
mkdir "$trial"
trial=$(cd "$trial" && pwd)
unset PV_SHADOW PV_DOMAINS PV_DRIFT PV_CAPTURE PV_QA_CHECK PV_TOOLROOT
python3 -B "$here/prepare_cases.py" "$PV_CASES" --check
for arm in bound drain; do
    python3 -B "$here/replay_case.py" "$arm" "$trial/$arm" prepare
done
d="$trial/bound/run"
c="$trial/drain/run"
stem=p800_history_640_depth3
mkdir "$d/drain_variant"
cp "$c/long_variant/$stem.xpubin" "$d/drain_variant/"
case ${4:-cross} in
    cross) ;;
    repeat) touch "$d/repeat_writebacks" ;;
    *) exit 2 ;;
esac
export PV_CROSSOVER=3
bash "$here/natural.sh" "$d" portable drain-cross "$shards" "$count"
