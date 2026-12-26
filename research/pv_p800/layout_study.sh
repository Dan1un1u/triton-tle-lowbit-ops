#!/usr/bin/env bash
# Non-timing audit. Use the same 96 prompts as the repeated-generation study.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
dest=${1:?new pinned drain trial outside the repository}
n=${2:-16}
[[ "$n" == 4 || "$n" == 16 ]]
: "${PV_CASES:?T150 cases required}"
unset PV_SHADOW PV_CAPTURE PV_DOMAINS PV_DRIFT PV_QA_CHECK PV_CROSSOVER PV_TOOLROOT
python3 -B "$here/prepare_cases.py" "$PV_CASES" --check
python3 -B "$here/replay_case.py" drain "$dest" prepare
touch "$dest/run/repeat_layout_audit"
P800_TIMEOUT_SECONDS=${P800_TIMEOUT_SECONDS:-10800} bash "$here/natural.sh" "$dest/run" portable layouts 0,1,2,3,4,5 "$n"
