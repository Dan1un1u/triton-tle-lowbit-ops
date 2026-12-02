#!/usr/bin/env bash
set -euo pipefail

root=${1:?Usage: run_ascend_pair.sh PROJECT_ROOT preflight\|pair\|graph\|services\|candidate [BASELINE_REPORTS]}
operation=$2
baseline_reports=${3:-}
[[ "$operation" == preflight || "$operation" == pair || "$operation" == graph || "$operation" == services || "$operation" == candidate ]]
test -f "$root/.flagos-qwen3-int8"
exec 9>"$root/logs/ascend-baselines.lock"
flock -n 9

stock_image=local/flagos-qwen3-int8:ascend-flagtree-2507
candidate_image=local/flagos-qwen3-int8:ascend-tle-serial-2507
images=("$stock_image")
if [[ "$operation" != graph ]]; then images+=("$candidate_image"); fi
for image in "${images[@]}"; do
    test "$(docker image inspect --format '{{index .Config.Labels "flagos.project"}}' "$image")" = qwen3-int8-2507
done

check_devices() {
    local chip stats processes
    for chip in 0 1; do
        stats=$(npu-smi info -t usages -i 0 -c "$chip")
        processes=$(npu-smi info -t proc-mem -i 0 -c "$chip")
        printf '%s\n' "$stats" "$processes"
        if ! grep -Eq 'Aicore Usage Rate\(%\) +: 0([^0-9]|$)' <<<"$stats"; then
            printf 'ASCEND_DEVICE_BUSY chip=%s\n' "$chip" >&2
            exit 23
        fi
        if ! grep -Fq 'No process in device.' <<<"$processes"; then
            printf 'ASCEND_DEVICE_HAS_PROCESS chip=%s\n' "$chip" >&2
            exit 23
        fi
    done
}

args=(
    --pull=never --network none --ipc=private --shm-size=8g
    --label flagos.project=qwen3-int8-2507
    --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci_manager
    --device /dev/devmm_svm --device /dev/hisi_hdc
    -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e USE_FLAGGEMS=0
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1
    -e VLLM_HOST_IP=127.0.0.1
    -e NO_PROXY=127.0.0.1,localhost -e no_proxy=127.0.0.1,localhost
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
    -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro"
)
if [[ -f /etc/ascend_install.info ]]; then
    args+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

container_command() {
    local action=$1 image=$2 name=$3 plugins=$4
    shift 4
    local extra=()
    if [[ "$action" == run ]]; then extra+=(--rm); fi
    while [[ "$1" == -v ]]; do
        extra+=("$1" "$2")
        shift 2
    done
    docker "$action" "${args[@]}" --name "$name" -e "VLLM_PLUGINS=$plugins" \
        "${extra[@]}" --entrypoint /bin/bash "$image" -c '
        set -eo pipefail
        for env_script in /usr/local/Ascend/cann-9.0.0/set_env.sh /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
            if [[ -f "$env_script" ]]; then source "$env_script"; break; fi
        done
        exec "$@"
    ' bash "$@"
}

run_id=$(date -u +%Y%m%d-%H%M%S)
if [[ "$operation" == preflight ]]; then
    check_devices
    container_command run "$stock_image" "flagos-qwen3-int8-ascend-preflight-$run_id" ascend \
        -v "$root/tools/ascend_tp_preflight.py:/opt/flagos-qwen3-int8/ascend_tp_preflight.py:ro" \
        timeout 120s torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 \
        --master-port=29500 /opt/flagos-qwen3-int8/ascend_tp_preflight.py
    exit
fi

reports="$root/reports/ascend-$run_id"
arms=(float int8 int8-tle)
graph_args=()
bench_mount=()
compare_script="$root/tools/compare_e2e.py"
if [[ "$operation" == graph ]]; then
    graph_tools=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    reports="$root/reports/ascend-graph-$run_id"
    arms=(float int8)
    graph_args=(--graph)
    test -s "$graph_tools/bench_e2e.py"
    bench_mount=(-v "$graph_tools/bench_e2e.py:/opt/flagos-qwen3-int8/bench_e2e.py:ro")
    compare_script="$graph_tools/compare_e2e.py"
    test -s "$compare_script"
elif [[ "$operation" == candidate ]]; then
    [[ "$baseline_reports" == "$root/reports/"ascend-* ]]
    test -s "$baseline_reports/comparison.json"
    arms=(int8-tle)
    reports="$root/reports/ascend-serial-$run_id"
fi
if [[ "$operation" != services ]]; then
    python3 "$root/tools/fetch_checkpoints.py" --verify-only \
        --manifest "$root/tools/checkpoints.json" --destination "$root/models"
    mkdir -p "$reports"
    printf 'ASCEND_BENCH_REPORTS=%s\n' "$reports"
fi
for arm in "${arms[@]}"; do
    image=$stock_image
    model=$arm
    plugins=ascend
    provider_args=()
    if [[ "$arm" == int8-tle ]]; then
        image=$candidate_image
        model=int8
        plugins=ascend,flagos_int8_gemm
        provider_args=(--gemm-provider tle)
    fi
    if [[ "$operation" != services ]]; then
        check_devices
        container_command run "$image" "flagos-qwen3-int8-ascend-$arm-$run_id" "$plugins" \
            -v "$root/models:/models:ro" -v "$reports:/reports" "${bench_mount[@]}" \
            python3 /opt/flagos-qwen3-int8/bench_e2e.py \
            --model "/models/$model" --tokenizer /models/float --mode "$model" \
            --tp 2 --dtype bfloat16 --output "/reports/$arm" "${provider_args[@]}" "${graph_args[@]}"
    else
        name="flagos-qwen3-2507-ascend-$arm"
        if docker container inspect "$name" >/dev/null 2>&1; then
            test "$(docker inspect --format '{{index .Config.Labels "flagos.project"}}' "$name")" = qwen3-int8-2507
            test "$(docker inspect --format '{{.Image}}' "$name")" = "$(docker image inspect --format '{{.Id}}' "$image")"
        else
            container_command create "$image" "$name" "$plugins" -v "$root/models:/models:ro" \
                vllm serve "/models/$model" --served-model-name qwen3-30b-a3b-2507 --tokenizer /models/float \
                --host 127.0.0.1 --port 8000 --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 32896 \
                --max-num-batched-tokens 8192 --max-num-seqs 8 --gpu-memory-utilization 0.9 \
                --no-enable-prefix-caching --enable-chunked-prefill --enforce-eager >/dev/null
        fi
        docker inspect --format 'ASCEND_SERVICE {{.Name}} {{.State.Status}} {{.Image}}' "$name"
    fi
done
if [[ "$operation" == pair || "$operation" == graph ]]; then
    python3 "$compare_script" "$reports/float" "$reports/int8" | tee "$reports/comparison.json"
    if [[ "$operation" == pair ]]; then
        python3 "$root/tools/compare_e2e.py" "$reports/int8" "$reports/int8-tle" | tee "$reports/comparison-tle.json"
    fi
    printf 'ASCEND_COMPARISONS_DONE=yes\n'
elif [[ "$operation" == candidate ]]; then
    python3 "$root/tools/compare_e2e.py" "$baseline_reports/int8" "$reports/int8-tle" | tee "$reports/comparison-tle.json"
    printf 'ASCEND_CANDIDATE_DONE=yes\n'
fi
