#!/usr/bin/env bash
set -euo pipefail

arm=${1:?use bf16, bf16-shared-attention, w8a8, vendor-w8a8 or portable}
run=${2:?use a new run name}
gpu=${3:?select an idle physical S5000}
shift 3
[[ "$run" =~ ^[a-z0-9][a-z0-9-]+$ ]]
[[ "$gpu" =~ ^[0-7]$ ]]
vendor_int8=0
case "$arm" in
    bf16) model=float; shared=0 ;;
    bf16-shared-attention) model=float; shared=attention ;;
    w8a8) model=int8; shared=0 ;;
    vendor-w8a8) model=int8; shared=0; vendor_int8=1 ;;
    portable) model=int8; shared=1 ;;
    *) exit 2 ;;
esac

project=${FLAGOS_S5000_ROOT:-/data/flagos-qwen3-s5000}
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
overlay=${FLAGOS_S5000_OVERLAY:-"$project/deps/flagtree-0.7.0-mthreads3.6"}
cuda_api=${FLAGOS_S5000_CUDA_API:-"$project/deps/torchada-0.1.115"}
image=${FLAGOS_S5000_IMAGE:-harbor.baai.ac.cn/flagtree/flagtree-mthreads3.6-py310-torch2.7.1-musa5.1.0-ubuntu22.04:202605-base}
results="$project/reports/$run"
official_image=${FLAGOS_S5000_OFFICIAL_IMAGE:-${FLAGOS_S5000_OFFICIAL_BF16:-0}}
test -s "$project/models/$model/.checkpoint.json"
test -s "$project/models/float/tokenizer.json"
runtime_mounts=()
if [[ "$official_image" == 1 ]]; then
    if [[ -z "${FLAGOS_S5000_IMAGE:-}" ]]; then
        printf 'The vendor release benchmark requires an explicit image\n' >&2
        exit 2
    fi
    runtime_env=(-e FLAGOS_S5000_OFFICIAL_IMAGE=1 -e MUSA_VISIBLE_DEVICES=0)
    if [[ "$shared" != 0 ]]; then
        test -f "$overlay/triton/experimental/tle/__init__.py"
        runtime_env+=(-e PYTHONPATH=/flagtree:/flagos-src)
        runtime_mounts+=(--mount "type=bind,src=$overlay,dst=/flagtree,readonly")
    fi
else
    test -f "$overlay/triton/__init__.py"
    test -f "$cuda_api/torchada/__init__.py"
    runtime_env=(
        -e USE_FLAGGEMS=0 -e VLLM_PLUGINS= -e VLLM_MUSA_ENABLE_MOE_TRITON=1
        -e PYTHONPATH=/flagos-src:/flagtree:/torchada
    )
    if [[ -n "${FLAGOS_S5000_ATTENTION_BACKEND:-}" ]]; then
        runtime_env+=(-e "VLLM_ATTENTION_BACKEND=$FLAGOS_S5000_ATTENTION_BACKEND")
    fi
    runtime_mounts=(
        --mount "type=bind,src=$overlay,dst=/flagtree,readonly"
        --mount "type=bind,src=$cuda_api,dst=/torchada,readonly"
    )
fi
if [[ "$shared" != 0 && -n "${FLAGOS_TLE_PAGED_TUNING:-}" ]]; then
    tuning=$(realpath -- "$FLAGOS_TLE_PAGED_TUNING")
    test -s "$tuning"
    runtime_env+=(-e FLAGOS_TLE_PAGED_TUNING=/flagos-paged-tiles.json)
    runtime_mounts+=(--mount "type=bind,src=$tuning,dst=/flagos-paged-tiles.json,readonly")
fi
if [[ "$shared" == 1 && "${FLAGOS_S5000_INDEXED_MOE_DECODE:-0}" == 1 ]]; then
    runtime_env+=(-e FLAGOS_S5000_INDEXED_MOE_DECODE=1)
fi
if [[ "$shared" != 0 && "${FLAGOS_S5000_TME_PREFILL:-0}" == 1 ]]; then
    runtime_env+=(-e FLAGOS_S5000_TME_PREFILL=1)
fi
if [[ "$shared" == 1 && "${FLAGOS_S5000_NATIVE_EXPERT_PREFILL:-0}" == 1 ]]; then
    runtime_env+=(-e FLAGOS_S5000_NATIVE_EXPERT_PREFILL=1)
fi
if [[ "$shared" == 1 && "${FLAGOS_S5000_DOWN_COLUMN_PACK:-0}" == 1 ]]; then
    runtime_env+=(-e FLAGOS_S5000_DOWN_COLUMN_PACK=1)
fi
if [[ "$shared" == 1 && "${FLAGOS_S5000_GATE_COLUMN_PACK:-0}" == 1 ]]; then
    runtime_env+=(-e FLAGOS_S5000_GATE_COLUMN_PACK=1)
    runtime_env+=(-e "FLAGOS_S5000_GATE_SHARED_LAYOUT=${FLAGOS_S5000_GATE_SHARED_LAYOUT:-0}")
fi
if [[ "$shared" == 1 && "${FLAGOS_S5000_FUSED_DECODE_DOWN:-0}" == 1 ]]; then
    runtime_env+=(-e FLAGOS_S5000_FUSED_DECODE_DOWN=1)
fi
if [[ "$shared" == 1 && "${FLAGOS_S5000_FUSED_DECODE_GATE_SWIGLU:-0}" == 1 ]]; then
    runtime_env+=(-e FLAGOS_S5000_FUSED_DECODE_GATE_SWIGLU=1)
fi
if [[ "$shared" == 1 ]]; then
    runtime_env+=(-e "FLAGOS_S5000_DECODE_ROUTER_PROJECTION=${FLAGOS_S5000_DECODE_ROUTER_PROJECTION:-1}")
    runtime_env+=(-e "FLAGOS_S5000_DECODE_ROUTER_TOPK=${FLAGOS_S5000_DECODE_ROUTER_TOPK:-0}")
fi
if [[ "$shared" == 1 ]]; then
    runtime_env+=(-e "FLAGOS_S5000_QKV_WRITEBACK=${FLAGOS_S5000_QKV_WRITEBACK:-off}")
    runtime_env+=(-e "FLAGOS_S5000_QKV_V_PAGE_TILE=${FLAGOS_S5000_QKV_V_PAGE_TILE:-0}")
    runtime_env+=(-e "FLAGOS_S5000_DECODE_SCALE_ORDER=${FLAGOS_S5000_DECODE_SCALE_ORDER:-0}")
    runtime_env+=(-e "FLAGOS_S5000_KEY_HEAD_MAJOR=${FLAGOS_S5000_KEY_HEAD_MAJOR:-0}")
    runtime_env+=(-e "FLAGOS_S5000_DECODE_O_QUANT_WARPS=${FLAGOS_S5000_DECODE_O_QUANT_WARPS:-4}")
    runtime_env+=(-e "FLAGOS_S5000_DECODE_RMSNORM_WARPS=${FLAGOS_S5000_DECODE_RMSNORM_WARPS:-4}")
    runtime_env+=(-e "FLAGOS_S5000_HISTORY_Q160_16K=${FLAGOS_S5000_HISTORY_Q160_16K:-0}")
    runtime_env+=(-e "FLAGOS_S5000_HISTORY_SHARED_BOUNDARY=${FLAGOS_S5000_HISTORY_SHARED_BOUNDARY:-0}")
    runtime_env+=(-e "FLAGOS_S5000_HISTORY_SHARED_BOUNDARY_8K=${FLAGOS_S5000_HISTORY_SHARED_BOUNDARY_8K:-0}")
    runtime_env+=(-e "FLAGOS_S5000_HISTORY_QSCALE_FMA=${FLAGOS_S5000_HISTORY_QSCALE_FMA:-0}")
    runtime_env+=(-e "FLAGOS_S5000_HISTORY_CACHED_ANCHOR=${FLAGOS_S5000_HISTORY_CACHED_ANCHOR:-0}")
    runtime_env+=(-e "FLAGOS_S5000_VENDOR_QK_ROPE=${FLAGOS_S5000_VENDOR_QK_ROPE:-all}")
fi
if ! mthreads-gmi | awk -v gpu="$gpu" '$1==gpu && /MTT S5000/ && /\|0%[[:space:]]+0MiB\(/ { idle=1 } END { exit !idle }'; then
    printf 'S5000 device %s is busy or unavailable\n' "$gpu" >&2
    exit 75
fi
mkdir -p "$project/reports"
mkdir "$results"
docker image inspect --format '{{.Id}}' "$image" > "$results/image-id"

rc=0
if [[ -n "${FLAGOS_S5000_TESTED_LIBRARY:-}" ]]; then
    runtime_mounts+=(--mount "type=bind,src=$FLAGOS_S5000_TESTED_LIBRARY,dst=/tested-history.so,readonly")
    runtime_env+=(-e FLAGOS_S5000_HISTORY_LIBRARY=/tested-history.so)
fi
docker run --rm --pull=never --runtime=mthreads --network none --ipc private --shm-size 8g \
    --name "flagos-s5000-$run" --label flagos.project=qwen3-s5000 \
    -e "MTHREADS_VISIBLE_DEVICES=$gpu" -e MTHREADS_DRIVER_CAPABILITIES=compute,utility \
    "${runtime_env[@]}" -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    -e "FLAGOS_S5000_SHARED=$shared" -e "FLAGOS_S5000_VENDOR_INT8=$vendor_int8" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -e VLLM_HOST_IP=127.0.0.1 -e GLOO_SOCKET_IFNAME=lo \
    -e TRITON_CACHE_DIR=/results/cache/triton -e VLLM_CACHE_ROOT=/results/cache/vllm \
    --mount "type=bind,src=$source_dir,dst=/flagos-src,readonly" \
    "${runtime_mounts[@]}" \
    --mount "type=bind,src=$project/models,dst=/models,readonly" \
    --mount "type=bind,src=$results,dst=/results" \
    --workdir /flagos-src --entrypoint python3 "$image" -m backends.mthreads_s5000.bench_32k \
    --arm "$arm" --model "/models/$model" --tokenizer /models/float \
    --trajectory /flagos-src/backends/tiangai150/baselines/qwen3-30b-20261204/trajectory.json \
    --output /results/requests.json "$@" > "$results/worker.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$results/exit-status"
grep -E 'FLAGOS_S5000_(DISPATCH|SAMPLE|RESULT)' "$results/worker.log" || true
exit "$rc"
