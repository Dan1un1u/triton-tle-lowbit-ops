#!/usr/bin/env bash
set -euo pipefail

root=$1
capture=${2:-full}
execution=${3:-eager}
[[ "$capture" == full || "$capture" == cuda ]]
[[ "$execution" == eager || "$execution" == graph ]]
test -f "$root/.flagos-qwen3-int8"
tool_dir=$(dirname -- "$(realpath "$0")")
source "$tool_dir/h100_device_options.sh"
exec 9>"$root/logs/h100-baselines.lock"
flock -n 9

image=local/flagos-qwen3-int8:h100-bench-2507
test "$(docker image inspect --format '{{.Id}}' "$image")" = sha256:075ef22cae451d4ca8924dacca6b4f64a5905733c3757756bcab2b842212cb0a
gpu=7
h100_device_options "$gpu"
run_id=$(date -u +%Y%m%d-%H%M%S)
reports="$root/reports/profile-h100-$run_id"
scope_flag=1
extra_args=()
if [[ "$capture" == cuda ]]; then
    reports="$root/reports/profile-h100-cuda-$run_id"
    scope_flag=0
    extra_args+=(--cuda-only)
fi
if [[ "$execution" == graph ]]; then
    reports="$root/reports/profile-h100-graph-$capture-$run_id"
    extra_args+=(--graph)
fi
mkdir -p "$reports"
printf 'H100_PROFILE_REPORTS=%s GPU=%s DRIVER=%s\n' "$reports" "$gpu" "$H100_DRIVER"

for mode in float int8; do
    test -s "$root/models/$mode/.checkpoint.json"
    usage=$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    [[ "$usage" == '0, 0' ]]
    name="flagos-qwen3-2507-h100-profile-$mode-$run_id"
    printf 'H100_PROFILE_BEGIN=%s CONTAINER=%s\n' "$mode" "$name"
    if ! docker run --rm --pull=never --runtime runc --network none --ipc=private --shm-size=8g \
        --name "$name" --label flagos.project=qwen3-int8-2507 --security-opt seccomp=unconfined \
        "${H100_DEVICES[@]}" \
        -e "CUDA_VISIBLE_DEVICES=$H100_CUDA_UUID" -e VLLM_PLUGINS= -e USE_FLAGGEMS=0 \
        -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e "VLLM_CUSTOM_SCOPES_FOR_PROFILING=$scope_flag" \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e VLLM_NO_USAGE_STATS=1 \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e NO_PROXY=127.0.0.1,localhost -e no_proxy=127.0.0.1,localhost \
        -v "$root/models:/models:ro" -v "$reports:/reports" -v "$tool_dir:/work:ro" --entrypoint /bin/bash "$image" -c '
            export LD_LIBRARY_PATH="/run/flagos/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export PYTHONPATH="/work${PYTHONPATH:+:$PYTHONPATH}"
            exec python3 /work/profile_decode.py "$@"
        ' bash --mode "$mode" --output "/reports/$mode" "${extra_args[@]}" >"$reports/$mode-bench.log" 2>&1; then
        tail -n 24 "$reports/$mode-bench.log" >&2
        if [[ -f "$reports/$mode/server.log" ]]; then
            tail -n 35 "$reports/$mode/server.log" >&2
        fi
        exit 1
    fi
    grep -E '^QWEN_(SERVER_READY|BENCH_DONE|DECODE_TRACE)' "$reports/$mode-bench.log"
done
printf 'H100_PROFILE_CAPTURE_DONE=%s\n' "$reports"
