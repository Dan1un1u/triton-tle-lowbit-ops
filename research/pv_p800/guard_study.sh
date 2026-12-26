#!/usr/bin/env bash
# Same engine, eight visits to each prompt, four in each schedule.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
dest=${1:?new early-flags directory outside the repository}
count=${2:-16}
[[ "$count" == 4 || "$count" == 16 ]]
: "${PV_CASES:?verified T150 inputs}"
unset PV_SHADOW PV_CAPTURE PV_DOMAINS PV_DRIFT PV_QA_CHECK PV_TOOLROOT
python3 -B "$here/prepare_cases.py" "$PV_CASES" --check
python3 -B "$here/replay_case.py" early-flags "$dest" prepare
PV_CROSSOVER=4 P800_TIMEOUT_SECONDS=${P800_TIMEOUT_SECONDS:-10800} bash "$here/natural.sh" "$dest/run" portable guard-toggle 0,1,2,3,4,5 "$count"
