#!/usr/bin/env bash
# Reuse the handoff's Docker environment and source a separate natural driver.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bench=$(cd "$here/../../benchmarks/kunlun_p800" && pwd)
trial=$(realpath -m "$1")
arm=$2
tag=$3
shards=${4:-0,1,2,3,4,5}
count=${5:-64}
: "${PV_CASES:?folder containing fresh1/inputs and ref}"
[[ $tag =~ ^[a-zA-Z0-9_-]+$ && ! -e "$trial/results/$tag.json" ]]
if [[ ! -e $trial ]]; then bash "$bench/replay.sh" prepare "$trial"; fi
python3 "$bench/stage.py" --check "$trial"
python3 "$here/natural_stage.py" "$trial" "$arm" "$PV_CASES/ref" "$shards" "$count"
# XProfiler is off. Never mount any model, fixture or test input writable.
export PV_BENCH="$bench" P800_TIMEOUT_SECONDS=${P800_TIMEOUT_SECONDS:-5400}
sed -e 's#^here=.*#here=$PV_BENCH#' \
    -e 's#--pull=never --network none#--pull=never --network none -e "P800_MOE_SCALE_AUDIT=${P800_MOE_SCALE_AUDIT:-0}"#' \
    -e 's#^tracing=1#tracing=0#' \
    -e 's@-v "$P800_MODEL_DIR:/models:ro"@-v "$PV_CASES:/cases:ro" -v "$P800_MODEL_DIR:/models:ro"@' \
    -e 's#/probe/official/model_timeline_official.py#/probe/natural_official/natural_model.py#' \
    -e 's#/probe/model_timeline.py#/probe/natural_model.py#' \
    -e 's#PYTHONPATH=/probe/official#PYTHONPATH=/probe/natural_official#' \
    "$bench/run_arm.sh" > "$trial/natural_arm.sh"
bash "$trial/natural_arm.sh" "$trial" "$arm" "$tag" "$count" natural
