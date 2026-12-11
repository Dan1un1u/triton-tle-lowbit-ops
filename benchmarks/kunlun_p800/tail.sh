#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 || $# > 3 )); then
    printf '%s\n' 'Usage: tail.sh profile|timing RUN_DIR [CANDIDATE_STEM]' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
source "$here/runtime.sh"
source "$here/device.sh"
: "${P800_TAIL_FIXTURES:?Set P800_TAIL_FIXTURES to the shared tail input directory}"
test -f "$P800_TAIL_FIXTURES/tail-layer-144.pt"
test -f "$P800_TAIL_FIXTURES/tail-layer-191.pt"
mode=$1
run=$2
if [[ ! -e "$run" ]]; then python3 "$here/stage.py" "$run"; fi
cd "$run"
test -f replay-source.json
cp long_variant/p800_history_640_depth3.xpubin .
case "$mode" in
    profile) args=(check_k640_stage_clocks.py 144 191) ;;
    timing)
        candidate="${3:-p800_history_640_depth3}"
        [[ "$candidate" =~ ^[a-zA-Z0-9_]+$ ]] && test -f "$candidate.xpubin"
        args=(check_k640_pv_schedule.py "$candidate" 144 191)
        ;;
    *) printf 'Unknown tail replay mode: %s\n' "$mode" >&2; exit 2 ;;
esac
name="p800-tail-$(date +%s)-$$"
trap 'docker stop --time 5 "$name" >/dev/null 2>&1 || true' EXIT
timeout --kill-after=12s "${P800_TIMEOUT_SECONDS:-240}s" docker run --rm --name "$name" \
    --pull=never --network none --ipc=private --shm-size=2g \
    --ulimit core=0:0 --device="$P800_DEVICE" --device=/dev/xpuctrl -w /probe \
    -v "$PWD:/probe:rw" -v "$P800_FLAGTREE_DIR:/flagtree:ro" -v "$P800_TAIL_FIXTURES:/input:ro" \
    -e "P800_EXPECTED_UUID=$uuid" -e TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=0 -e CUDA_VISIBLE_DEVICES=0 \
    -e XPU_USE_DEFAULT_CTX=1 -e XMLIR_FORCE_USE_XPU_GRAPH=1 -e XPU_EVENT_KL3_ENABLE=1 \
    -e XPU_ENABLE_PROFILER_TRACING=0 -e XPU_CUPTI_ENABLE_DEVICE=0 -e XMLIR_MATMUL_FAST_MODE=0 \
    -e TRITON_XPU_TARGET_BACKEND=xpu -e TRITONXPU_PER_OP_DECISION=0 \
    -e FLAGOS_P800_DECODE_QK_BATCH4=1 -e FLAGOS_P800_PACK_DECODE_QKV=1 \
    -e FLAGOS_P800_NATIVE_DECODE_QK=1 -e FLAGOS_P800_INT8_SDNN=1 \
    -e FLAGOS_P800_DECODE_VECTOR_OPERAND=1 -e FLAGOS_P800_FOLD_DECODE_V=1 \
    -e FLAGOS_P800_FAST_DECODE_SOFTMAX=1 -e P800_PAIR_COUNT=224 -e OMP_NUM_THREADS=6 \
    --entrypoint /bin/bash "$P800_IMAGE" -c '
        set -euo pipefail
        export PATH=/root/miniconda/envs/python310_torch29_cuda/bin:$PATH
        export PYTHONPATH=/flagtree:/probe/shared:/probe
        export TRITON_CACHE_DIR=/probe/cache/triton
        xpu-smi -L | grep -F -- "$P800_EXPECTED_UUID"
        exec python -u "$@"
    ' _ "${args[@]}" 2>&1 | tee "tail-$mode.log"
