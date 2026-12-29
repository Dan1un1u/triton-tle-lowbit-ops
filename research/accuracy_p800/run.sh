#!/usr/bin/env bash
set -euo pipefail
src=$(realpath -e "$1")
out=$(realpath -m "$2")
export P800_HOLDOUT_DIR=$(realpath -e "$3")
export P800_TIMEOUT_SECONDS=${P800_TIMEOUT_SECONDS:-22000}
export P800_MOE_SCALE_AUDIT=1
here=$(cd "$(dirname "$0")" && pwd)
bench="$here/../../benchmarks/kunlun_p800"
shift 3
python3 -B "$here/stage.py" "$src" "$out" "$P800_HOLDOUT_DIR" "$@"
arm=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"])' "$out/study.json")
cd "$out"
bash "$bench/run_arm.sh" "$out" "$arm" study 1 quality
python3 -c 'import json; assert json.load(open("results/study.json"))["completed"]'
