#!/usr/bin/env bash
# Four settings in one engine, identical experts and K640, no XProfiler.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
dest=${1:?new private directory}
count=${2:-64}
shards=0,1,2,3,4,5
case "$count" in
    4) shards=0 ;;
    16|64) ;;
    *) exit 2 ;;
esac
: "${PV_CASES:?verified T150 inputs}"
unset PV_SHADOW PV_CAPTURE PV_DOMAINS PV_DRIFT PV_QA_CHECK PV_TOOLROOT
python3 -B "$here/prepare_cases.py" "$PV_CASES" --check
python3 -B "$here/replay_case.py" early-flags "$dest" prepare
PV_CROSSOVER=5 P800_TIMEOUT_SECONDS=${P800_TIMEOUT_SECONDS:-14400} \
    bash "$here/natural.sh" "$dest/run" portable joint-cross "$shards" "$count"
