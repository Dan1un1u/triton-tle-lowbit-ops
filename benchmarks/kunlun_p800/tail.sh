#!/usr/bin/env bash
set -euo pipefail
usage() {
    printf '%s\n' 'Usage: tail.sh profile|timing RUN_DIR [CANDIDATE_STEM] [--exact]' >&2
    exit 2
}
(( $# >= 2 )) || usage
mode=$1
run=$2
shift 2
case "$mode" in
    profile)
        echo "Legacy clocks target the old PV kernel. Use replay.sh profile with a new directory." >&2
        exit 2 ;;
    timing)
        candidate=p800_history_640_depth3
        if (( $# )) && [[ "$1" != --* ]]; then
            candidate=$1
            shift
        fi
        [[ "$candidate" =~ ^[a-zA-Z0-9_]+$ ]] || usage
        args=(check_k640_pv_schedule.py "$candidate" 144 191)
        if [[ "${1:-}" == --exact ]]; then
            args+=(--exact)
            shift
        fi
        ;;
    *) usage ;;
esac
(( $# == 0 )) || usage

here=$(cd "$(dirname "$0")" && pwd)
source "$here/runtime.sh"
source "$here/device.sh"
: "${P800_TAIL_FIXTURES:?Set P800_TAIL_FIXTURES to the shared tail input directory}"
p800_verify_environment --tail-fixtures "$P800_TAIL_FIXTURES"
if [[ ! -e "$run" ]]; then bash "$here/replay.sh" prepare "$run"; fi
python3 "$here/stage.py" --check "$run"
cd "$run"
# Keep the root load for the control independent of the staged model binary.
stock="$here/../../baselines/kunlun_p800/qwen3-30b-20261211/native/long_variant/p800_history_640_depth3.xpubin"
printf '%s  %s\n' 9c173181dcf7bf0170a0f73b77e68204ceeb4c900d0cb25433ddefbd245aec55 "$stock" | sha256sum --check -
cp "$stock" .
if [[ "$mode" == timing && "$candidate" == p800_history_640_depth3 ]]; then
    python3 "$here/check_attention.py" before-tail
fi
if [[ "$mode" == timing && ! -f "$candidate.xpubin" ]]; then
    printf 'Missing candidate binary: %s.xpubin\n' "$candidate" >&2
    exit 2
fi
name="p800-tail-$(date +%s)-$$"
trap 'docker stop --time 5 "$name" >/dev/null 2>&1 || true' EXIT
timeout --kill-after=12s "${P800_TIMEOUT_SECONDS:-600}s" docker run --rm --name "$name" \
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
        xpu-smi -L | grep -E "^XPU[[:space:]]+0:" | grep -F -- "(UUID: $P800_EXPECTED_UUID)"
        exec python -u "$@"
    ' _ "${args[@]}" 2>&1 | tee "tail-$mode.log"
