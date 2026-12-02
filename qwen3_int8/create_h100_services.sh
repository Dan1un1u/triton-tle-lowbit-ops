#!/usr/bin/env bash
set -euo pipefail

root=$1
gpu=$2
test -f "$root/.flagos-qwen3-int8"
for mode in float int8; do test -s "$root/models/$mode/.checkpoint.json"; done
source "$(dirname -- "${BASH_SOURCE[0]}")/h100_device_options.sh"
h100_device_options "$gpu"

for arm in float int8 int8-tle; do
    container="flagos-qwen3-2507-h100-$arm"
    image=local/flagos-qwen3-int8:h100-bench-2507
    mode=$arm
    plugins=
    if [[ "$arm" == int8-tle ]]; then
        image=local/flagos-qwen3-int8:h100-tle-2507
        mode=int8
        plugins=flagos_int8_gemm
    fi
    test "$(docker image inspect --format '{{index .Config.Labels "flagos.project"}}' "$image")" = qwen3-int8-2507
    if docker container inspect "$container" >/dev/null 2>&1; then
        test "$(docker inspect --format '{{index .Config.Labels "flagos.project"}}' "$container")" = qwen3-int8-2507
        test "$(docker inspect --format '{{.Image}}' "$container")" = "$(docker image inspect --format '{{.Id}}' "$image")"
    else
        docker create --pull=never --runtime runc --network none --ipc=private --shm-size=8g \
            --name "$container" --label flagos.project=qwen3-int8-2507 \
            --security-opt seccomp=unconfined "${H100_DEVICES[@]}" \
            -e "CUDA_VISIBLE_DEVICES=$H100_CUDA_UUID" -e "VLLM_PLUGINS=$plugins" \
            -e USE_FLAGGEMS=0 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
            -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
            -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
            -e NO_PROXY=127.0.0.1,localhost -e no_proxy=127.0.0.1,localhost \
            -v "$root/models:/models:ro" --entrypoint /bin/bash "$image" -c '
                export LD_LIBRARY_PATH="/run/flagos/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                exec vllm serve "$@"
            ' bash "/models/$mode" --served-model-name qwen3-30b-a3b-2507 --tokenizer /models/float \
            --host 127.0.0.1 --port 8000 --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 32896 \
            --max-num-batched-tokens 8192 --max-num-seqs 8 --gpu-memory-utilization 0.9 \
            --no-enable-prefix-caching --enable-chunked-prefill --enforce-eager >/dev/null
    fi
    docker inspect --format 'H100_SERVICE {{.Name}} {{.State.Status}} {{.Image}}' "$container"
done
