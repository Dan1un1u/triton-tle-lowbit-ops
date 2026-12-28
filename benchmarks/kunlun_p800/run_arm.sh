#!/usr/bin/env bash
set -euo pipefail
trial=$1
arm=$2
variant=$3
repeats=$4
mode=$5
here=$(cd "$(dirname "$0")" && pwd)
source "$here/runtime.sh"
source "$here/frozen_env.sh"
: "${P800_MODEL_DIR:?Set P800_MODEL_DIR to the directory that contains both checkpoints}"
source "$here/device.sh"

bf16=Qwen3-30B-A3B-Instruct-2507
w8a8=Qwen3-30B-A3B-Instruct-2507-RedHatAI-W8A8
model=$w8a8
precision=w8a8
if [[ "$arm" == bf16 ]]; then
    model=$bf16
    precision=bf16
fi
p800_verify_environment --model-config "$P800_MODEL_DIR/$model/config.json" --precision "$precision"
test -f "$P800_MODEL_DIR/$bf16/tokenizer.json"
native=0 resident=0 headnorm=0 vector=1
tracing=0
entry=(--entrypoint /bin/bash "$P800_IMAGE" -c)
if [[ "$arm" == portable ]]; then
    native=1 resident=1 headnorm=1 tracing=0
    # The selected P800 graph counts active pages once per Decode step.
    if [[ -f "$trial/p800_pv_config.hpp" ]] &&
            grep -qxF '#define PV_DECODE_COUNTS 1' "$trial/p800_pv_config.hpp"; then
        export FLAGOS_P800_NATIVE_DECODE_PAGE_COUNTS=1
    fi
    if [[ "$mode" == profile ]]; then
        tracing=1
        entry=(--entrypoint /usr/local/xprofiler/bin/xprofiler "$P800_IMAGE"
            --xpu=0 --xputx --resolution-interval=1000 --sampling-interval=5000
            --socket-path=/tmp/ --export-profile="/probe/traces/$variant.device.json" /bin/bash -c)
    fi
fi
env=(
    -e "P800_EXPECTED_UUID=$uuid"
    -e "P800_MOE_SCALE_AUDIT=${P800_MOE_SCALE_AUDIT:-1}"
    -e TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=0
    -e CUDA_VISIBLE_DEVICES=0
    -e XMLIR_FORCE_USE_XPU_GRAPH=1
    -e XMLIR_MATMUL_FAST_MODE=0
    -e XPU_EVENT_KL3_ENABLE=1
    -e TRITONXPU_PER_OP_DECISION=0
    -e TRITON_XPU_TARGET_BACKEND=xpu
    -e "P800_SHORT_CONTEXTS=$P800_SHORT_CONTEXTS"
    -e XPU_USE_DEFAULT_CTX=1
    -e XPU_CUPTI_ENABLE_DEVICE=0
    -e OMP_NUM_THREADS=8
    -e MKL_NUM_THREADS=8
    -e PYTORCH_NO_XPU_MEMORY_CACHING=0
    -e VLLM_USE_V1=1
    -e VLLM_HOST_IP=127.0.0.1
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn
    -e "FLAGOS_P800_PREFILL_PAGE_VALUES=$FLAGOS_P800_PREFILL_PAGE_VALUES"
    -e "FLAGOS_P800_PREFILL_SCALE_DMA=$FLAGOS_P800_PREFILL_SCALE_DMA"
    -e "FLAGOS_P800_RESIDENT_DECODE_SCALES=$resident"
    -e "FLAGOS_P800_DECODE_HEAD_NORM=$headnorm"
    -e "FLAGOS_P800_DECODE_QK_BATCH4=$FLAGOS_P800_DECODE_QK_BATCH4"
    -e "FLAGOS_P800_NATIVE_DECODE_QK=$native"
    -e FLAGOS_P800_FAST_DECODE_SOFTMAX=1
    -e XVLLM_FUSED_SLOT_MAPPING=1
    -e FLAGOS_P800_REUSE_PAGE_COUNTS=1
    -e FLAGOS_P800_PREFILL_BALANCED_VISIBLE=1
    -e FLAGOS_P800_STREAM_PREFIX=inplace
    -e FLAGOS_P800_PACK_DECODE_QKV=1
    -e FLAGOS_P800_PACKED_MOE_PREFILL=1
    -e FLAGOS_P800_PACKED_MOE_M128=1
    -e FLAGOS_P800_PREFIX_SINGLE_SPAN=1
    -e FLAGOS_P800_INT8_SDNN=1
    -e "FLAGOS_P800_NATIVE_DECODE_PAGE_COUNTS=${FLAGOS_P800_NATIVE_DECODE_PAGE_COUNTS:-0}"
    -e "FLAGOS_P800_DECODE_PAIR_VECTOR=${FLAGOS_P800_DECODE_PAIR_VECTOR:-0}"
    -e "FLAGOS_P800_DECODE_FP16_SCORE_BRIDGE=${FLAGOS_P800_DECODE_FP16_SCORE_BRIDGE:-0}"
    -e "FLAGOS_P800_DECODE_PV_HANDOFF=${FLAGOS_P800_DECODE_PV_HANDOFF:-current}"
    -e FLAGOS_P800_DECODE_LAYOUT=physical
    -e FLAGOS_P800_PREFIX_MASS_GUARD=1
    -e FLAGOS_NATIVE_PREFILL_RECURRENCE=0
    -e ENABLE_VLLM_FAST_ATTN=1
    -e FLAGOS_P800_NORM_TILE=16
    -e FLAGOS_P800_SWIGLU_TILE=128
    -e FLAGOS_P800_FOLD_DECODE_V=1
    -e "FLAGOS_P800_DECODE_VECTOR_OPERAND=$vector"
    -e "P800_MERGE_ROWS=${P800_MERGE_ROWS:-0}"
    -e USE_FLAGGEMS=0
    -e HF_HUB_OFFLINE=1
    -e TRANSFORMERS_OFFLINE=1
    -e VLLM_NO_USAGE_STATS=1
    -e PYTHONUNBUFFERED=1
    -e "VLLM_CACHE_ROOT=/probe/cache/$arm"
)
env+=(-e "XPU_ENABLE_PROFILER_TRACING=$tracing")
if [[ "$arm" == portable ]]; then
    env+=(
        -e P800_QSCALE_TRIAL_MODE
        -e "P800_ROUTER_MODE="${P800_ROUTER_MODE:?}
        -e "FLAGOS_P800_PREFILL_HEAD_NORM_PIPELINE=${FLAGOS_P800_PREFILL_HEAD_NORM_PIPELINE:-0}"
        -e "FLAGOS_P800_DECODE_MERGE_O_QUANT=${FLAGOS_P800_DECODE_MERGE_O_QUANT:-0}"
        -e "FLAGOS_P800_DECODE_ROUTE_COMBINE=${FLAGOS_P800_DECODE_ROUTE_COMBINE:-0}"
        -e "FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE=${FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE:-0}"
        -e "FLAGOS_P800_DECODE_FP16_BRIDGE_VARIANT=${FLAGOS_P800_DECODE_FP16_BRIDGE_VARIANT:-current}"
        -e "FLAGOS_P800_DECODE_PACKED_RMSNORM=${FLAGOS_P800_DECODE_PACKED_RMSNORM:-0}"
        -e "P800_DECODE_NORM_FIXTURES=${P800_DECODE_NORM_FIXTURES:-0}"
        -e "FLAGOS_P800_PREFILL_RESIDUAL_PIPELINE=${FLAGOS_P800_PREFILL_RESIDUAL_PIPELINE:-0}"
        -e "FLAGOS_P800_PREFILL_NATIVE_ROUTE_PLAN=${FLAGOS_P800_PREFILL_NATIVE_ROUTE_PLAN:-0}"
        -e "FLAGOS_P800_PREFILL_OPTIMIZED_COMBINE=${FLAGOS_P800_PREFILL_OPTIMIZED_COMBINE:-0}"
        -e "FLAGOS_P800_PREFILL_TUNED_EXPERT_GEMM=${FLAGOS_P800_PREFILL_TUNED_EXPERT_GEMM:-0}"
        -e "P800_PREFILL_REPAIR_META_AB=${P800_PREFILL_REPAIR_META_AB:-0}"
        -e "P800_PREFILL_FAST_REPAIR_PLAN_AB=${P800_PREFILL_FAST_REPAIR_PLAN_AB:-0}"
        -e "P800_PREFILL_LONG_EXP_AB=${P800_PREFILL_LONG_EXP_AB:-0}"
        -e "P800_PREFILL_LONG_IO_AB=${P800_PREFILL_LONG_IO_AB:-0}"
        -e "FLAGOS_P800_PREFILL_LONG_IO=${FLAGOS_P800_PREFILL_LONG_IO:-0}"
        -e "FLAGOS_P800_PREFILL_LONG_EXP_PRESET=${FLAGOS_P800_PREFILL_LONG_EXP_PRESET:-0}"
        -e "FLAGOS_P800_PREFILL_REPAIR_FAST_PLAN=${FLAGOS_P800_PREFILL_REPAIR_FAST_PLAN:-0}"
        -e "FLAGOS_P800_PREFILL_REPAIR_PACK_META=${FLAGOS_P800_PREFILL_REPAIR_PACK_META:-0}"
        -e "P800_PREFILL_EXPERT_GEMM_AB=${P800_PREFILL_EXPERT_GEMM_AB:-0}"
        -e "P800_PREFILL_MOE_AB=${P800_PREFILL_MOE_AB:-0}"
        -e "P800_PREFILL_MIXED_SMEM_NORM_AB=${P800_PREFILL_MIXED_SMEM_NORM_AB:-0}"
        -e "FLAGOS_P800_DECODE_SPLIT_NORM=${FLAGOS_P800_DECODE_SPLIT_NORM:-0}"
        -e "FLAGOS_P800_PREFILL_MIXED_GUARDED=${FLAGOS_P800_PREFILL_MIXED_GUARDED:-0}"
        -e "P800_PREFILL_GUARDED_NORM_AB=${P800_PREFILL_GUARDED_NORM_AB:-0}"
        -e "P800_PREFILL_LONG_WORKSPACE=${P800_PREFILL_LONG_WORKSPACE:-0}"
        -e "P800_PREFILL_LONG_WORKSPACE_AB=${P800_PREFILL_LONG_WORKSPACE_AB:-0}"
        -e "P800_PREFILL_LONG_PAGED_V=${P800_PREFILL_LONG_PAGED_V:-0}"
        -e "P800_PREFILL_LONG_PAGED_V_AB=${P800_PREFILL_LONG_PAGED_V_AB:-0}"
        -e "P800_PREFILL_PAGE_IDS=${P800_PREFILL_PAGE_IDS:-0}"
        -e "P800_PREFILL_PAGE_IDS_AB=${P800_PREFILL_PAGE_IDS_AB:-0}"
        -e "P800_PREFILL_REPAIR_COPY_AB=${P800_PREFILL_REPAIR_COPY_AB:-0}"
        -e "P800_PREFILL_REPAIR_COPY_BLOCK=${P800_PREFILL_REPAIR_COPY_BLOCK:-4096}"
        -e "FLAGOS_P800_DECODE_QK_NORM_ROPE=${FLAGOS_P800_DECODE_QK_NORM_ROPE:-0}"
        -e "P800_PREFILL_FUSED_RANGE_AB=${P800_PREFILL_FUSED_RANGE_AB:-0}"
        -e "P800_PREFILL_FUSED_RANGE=${P800_PREFILL_FUSED_RANGE:-0}"
        -e "P800_PREFILL_MIXED_EXPERT_M_AB=${P800_PREFILL_MIXED_EXPERT_M_AB:-0}"
        -e "FLAGOS_P800_PREFILL_MIXED_EXPERT_M=${FLAGOS_P800_PREFILL_MIXED_EXPERT_M:-0}"
        -e "FLAGOS_P800_PREFILL_MIXED_SMEM_NORM=${FLAGOS_P800_PREFILL_MIXED_SMEM_NORM:-0}"
        -e "P800_PREFILL_NORM_AB=${P800_PREFILL_NORM_AB:-0}"
        -e "FLAGOS_P800_PREFILL_BOUNDARY_NORM=${FLAGOS_P800_PREFILL_BOUNDARY_NORM:-0}"
        -e "FLAGOS_P800_DECODE_O_ACT_QUANT=${FLAGOS_P800_DECODE_O_ACT_QUANT:-0}"
        -e "FLAGOS_P800_PREFILL_O_ACT_VECTOR=${FLAGOS_P800_PREFILL_O_ACT_VECTOR:-0}"
        -e "FLAGOS_P800_DECODE_DIRECT_TILE=${FLAGOS_P800_DECODE_DIRECT_TILE:-0}"
        -e "FLAGOS_P800_NATIVE_DECODE_QKV=${FLAGOS_P800_NATIVE_DECODE_QKV:-0}"
        -e FLAGOS_P800_DECODE_QK_PIPELINE
    )
else
    env+=(
    )
fi
if [[ "$mode" == quality ]]; then
    env+=(-e P800_HOLDOUT=1 -v "${P800_HOLDOUT_DIR:?}:/heldout:ro")
fi
name="p800-replay-$(date +%s)-$$"
trap 'docker stop --time 5 "$name" >/dev/null 2>&1 || true' EXIT
timeout --kill-after=12s "${P800_TIMEOUT_SECONDS:-680}s" docker run \
    --rm --pull=never --network none --ipc=private --shm-size=8g \
    --device="$P800_DEVICE" --device=/dev/xpuctrl --name "$name" \
    -v "$P800_MODEL_DIR:/models:ro" -v "$trial:/probe:rw" -v "$trial/shared:/probe/shared:ro" \
    -v "$P800_FLAGTREE_DIR:/flagtree:ro" \
    "${env[@]}" \
    "${entry[@]}" '
      set -euo pipefail
      ulimit -c 0
      export PATH=/root/miniconda/envs/python310_torch29_cuda/bin:$PATH
      export TRITON_CACHE_DIR=/probe/cache/triton
      xpu-smi -L | grep -E "^XPU[[:space:]]+0:" | grep -F -- "(UUID: $P800_EXPECTED_UUID)"
      export P800_VERIFIED_UUID="$P800_EXPECTED_UUID"
      if [ "$2" = portable ]; then
          export PYTHONPATH=/flagtree:/probe/shared:/probe${P800_HOLDOUT:+:/probe/evaluation}
          exec python -u /probe/model_timeline.py "$@"
      fi
      export PYTHONPATH=/probe/official${P800_HOLDOUT:+:/probe/evaluation}
      exec python -u /probe/official/model_timeline_official.py "$@"
    ' _ --arm "$arm" --model "/models/$model" --tokenizer "/models/$bf16" \
    --trajectory /probe/trajectory.json --warmup 1 --repeats "$repeats" --output "/probe/results/$variant.json"
