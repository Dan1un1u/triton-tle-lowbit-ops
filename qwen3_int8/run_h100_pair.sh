#!/usr/bin/env bash
set -euo pipefail

root=${1:?Usage: run_h100_pair.sh PROJECT_ROOT [bfloat16|float16] [--graph | BASELINE_REPORTS GPU]}
dtype=${2:-bfloat16}
baseline_reports=${3:-}
graph_args=()
bench_mount=()
report_prefix=h100
[[ "$dtype" == bfloat16 || "$dtype" == float16 ]]
test -f "$root/.flagos-qwen3-int8"
tool_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$tool_dir/h100_device_options.sh"
if [[ "$baseline_reports" == --graph ]]; then
    baseline_reports=
    report_prefix=h100-graph
    graph_args=(--graph)
    test -s "$tool_dir/bench_e2e.py"
    bench_mount=(-v "$tool_dir/bench_e2e.py:/opt/flagos-qwen3-int8/bench_e2e.py:ro")
fi
exec 9>"$root/logs/h100-baselines.lock"
flock -n 9

wait_for_checkpoint() {
    local mode=$1 pid state command
    while [[ ! -f "$root/models/$mode/.checkpoint.json" ]]; do
        pid=$(cat "$root/logs/download.pid" 2>/dev/null || true)
        if [[ "$pid" =~ ^[0-9]+$ ]]; then
            state=$(ps -o stat= -p "$pid" 2>/dev/null || true)
            command=$(ps -o args= -p "$pid" 2>/dev/null || true)
            if [[ -n "$state" && "$state" != Z* && "$command" == *fetch_checkpoints.py* && "$command" == *"$root"* ]]; then
                sleep 10
                continue
            fi
        fi
        python3 "$root/tools/fetch_checkpoints.py" --manifest "$root/tools/checkpoints.json" \
          --destination "$root/models" --mode "$mode" --workers 4
    done
    printf 'MODEL_READY_FOR_RUN=%s\n' "$mode"
}

image=local/flagos-qwen3-int8:h100-bench-2507
arms=(float int8)
plugins=
provider_args=()
if [[ -n "$baseline_reports" ]]; then
    [[ "$baseline_reports" == "$root/reports/"h100-* ]]
    test -s "$baseline_reports/comparison.json"
    image=local/flagos-qwen3-int8:h100-tle-2507
    arms=(int8)
    plugins=flagos_int8_gemm
    provider_args=(--gemm-provider tle)
fi
test "$(docker image inspect --format '{{index .Config.Labels "flagos.project"}}' "$image")" = qwen3-int8-2507
wait_for_checkpoint float
wait_for_checkpoint int8
if [[ -n "$baseline_reports" ]]; then
    gpu=${4:?pass the GPU used for the stock W8A8 run}
else
    gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F ', ' '$2==0 && $3==0 {last=$1} END {print last}')
fi
test -n "$gpu"
h100_device_options "$gpu"
printf 'H100_BENCH_GPU=%s DRIVER=%s\n' "$gpu" "$H100_DRIVER"

run_id=$(date -u +%Y%m%d-%H%M%S)
reports="${baseline_reports:-$root/reports/$report_prefix-$run_id}"
mkdir -p "$reports"
printf 'H100_BENCH_REPORTS=%s\n' "$reports"
for mode in "${arms[@]}"; do
    gpu_status=$(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    if [[ "$gpu_status" != '0, 0' ]]; then
        printf 'H100_BENCH_DEVICE_BUSY gpu=%s status=%s\n' "$gpu" "$gpu_status" >&2
        exit 23
    fi
    arm=$mode
    if [[ -n "$baseline_reports" ]]; then
        arm=int8-tle
        if [[ -e "$reports/$arm" ]]; then arm="$arm-$run_id"; fi
    fi
    container="flagos-qwen3-int8-h100-$arm-$run_id"
    printf 'H100_BENCH_CONTAINER=%s\n' "$container"
    docker run --rm --pull=never --runtime runc --network none --ipc=private --shm-size=8g \
      --name "$container" --label flagos.project=qwen3-int8-2507 --security-opt seccomp=unconfined "${H100_DEVICES[@]}" \
      -e "CUDA_VISIBLE_DEVICES=$H100_CUDA_UUID" -e "VLLM_PLUGINS=$plugins" -e USE_FLAGGEMS=0 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e VLLM_NO_USAGE_STATS=1 \
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e NO_PROXY=127.0.0.1,localhost -e no_proxy=127.0.0.1,localhost \
      -v "$root/models:/models:ro" -v "$reports:/reports" "${bench_mount[@]}" --entrypoint /bin/bash "$image" -c '
        export LD_LIBRARY_PATH="/run/flagos/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        exec python3 /opt/flagos-qwen3-int8/bench_e2e.py "$@"
      ' bash --model "/models/$mode" --tokenizer /models/float --mode "$mode" --tp 1 --dtype "$dtype" \
      --output "/reports/$arm" "${provider_args[@]}" "${graph_args[@]}"
done
if [[ -n "$baseline_reports" ]]; then
    python3 "$root/tools/tle/compare_e2e.py" "$reports/int8" "$reports/$arm" | tee "$reports/comparison-tle.json"
    printf 'H100_CANDIDATE_DONE=yes\n'
    exit
fi
python3 "$tool_dir/compare_e2e.py" "$reports/float" "$reports/int8" | tee "$reports/comparison.json"
printf 'H100_BASELINES_DONE=yes\n'
