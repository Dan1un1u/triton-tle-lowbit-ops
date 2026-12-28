#!/usr/bin/env bash
# Natural generation is a separate experiment, never a source of latency numbers.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# != 3 ]]; then
    echo 'Usage: quality.sh prepare RAW_DATA_DIR HOLDOUT_DIR | custom|bf16|w8a8 RUN_DIR HOLDOUT_DIR' >&2
    exit 2
fi
mode=$1
run=$2
if [[ "$mode" == prepare ]]; then
    source "$here/runtime.sh"
    raw=$(realpath -e -- "$2")
    model="${P800_MODEL_DIR:?}/Qwen3-30B-A3B-Instruct-2507"
    p800_verify_environment --model-config "$model/config.json" --precision bf16
    mkdir -- "$3"
    dst=$(realpath -e -- "$3")
    docker run --rm --pull=never --network none --user "$(id -u):$(id -g)" \
        -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e RAYON_NUM_THREADS=4 -e OMP_NUM_THREADS=2 \
        -v "$here/evaluation:/assessment:ro" -v "$raw:/assets:ro" \
        -v "$model:/model:ro" -v "$dst:/out:rw" \
        --entrypoint /root/miniconda/envs/python310_torch29_cuda/bin/python "$P800_IMAGE" \
        -B /assessment/holdout_prepare.py /assets /model /out
    python3 "$here/evaluation/holdout_prepare.py" --check "$dst"
    exit 0
fi
case "$mode" in
    custom) arm=portable ;;
    bf16|w8a8) arm=$mode ;;
    *) exit 2 ;;
esac
P800_HOLDOUT_DIR=$(realpath -e -- "$3")
export P800_HOLDOUT_DIR
export P800_TIMEOUT_SECONDS=${P800_TIMEOUT_SECONDS:-7200}
python3 "$here/evaluation/holdout_prepare.py" --check "$P800_HOLDOUT_DIR"
if [[ ! -e "$run" ]]; then
    if [[ "$arm" == portable ]]; then
        bash "$here/replay.sh" prepare "$run"
    else
        python3 "$here/stage.py" "$run"
    fi
fi
python3 "$here/stage.py" --check "$run"
test ! -e "$run/profile-only"
if [[ "$arm" == portable && ! -f "$run/p800_history_640_depth3.json" ]]; then
    bash "$here/tail.sh" timing "$run"
fi
cd "$run"
if [[ "$arm" == portable ]]; then
    python3 "$here/check_attention.py" before-model
fi
tag="holdout-$mode"
test ! -e "results/$tag.json"
bash "$here/run_arm.sh" "$PWD" "$arm" "$tag" 1 quality 2>&1 | tee "$tag.log"
python3 "$here/evaluation/holdout_report.py" check "results/$tag.json" "$arm"
