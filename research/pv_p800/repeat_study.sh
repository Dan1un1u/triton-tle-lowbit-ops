#!/usr/bin/env bash
# Repetition diagnostics only. No crossover, no changes to decode.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
study=${1:?new private working directory}
count=${2:-16}
[[ "$count" == 4 || "$count" == 16 ]]
mkdir "$study"
study=$(realpath "$study")
: "${PV_CASES:?verified T150 inputs}"
unset PV_SHADOW PV_CAPTURE PV_DOMAINS PV_DRIFT PV_QA_CHECK PV_CROSSOVER PV_TOOLROOT
python3 -B "$here/prepare_cases.py" "$PV_CASES" --check
for tag in w8a8 drain; do
    python3 -B "$here/replay_case.py" "$tag" "$study/$tag" prepare
    d="$study/$tag/run"
    if [[ "$tag" == w8a8 ]]; then
        arm=w8a8
        mkdir -p "$d/natural_official"
        touch "$d/natural_official/repeat_same_inputs"
    else
        arm=portable
        touch "$d/repeat_same_inputs"
    fi
    bash "$here/natural.sh" "$d" "$arm" repeats 0,1,2,3,4,5 "$count"
done
