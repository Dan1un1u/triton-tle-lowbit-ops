#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    printf '%s\n' 'Usage: tail.sh timing|boundary RUN_DIR' >&2
    exit 2
fi
mode=$1
run=$2
mounts=()
case "$mode" in
    timing) args=(check_k640_pv_schedule.py p800_history_640_depth3 144 191) ;;
    boundary)
        : "${PV_PAGES_DIR:?Set PV_PAGES_DIR to the five trusted page snapshots}"
        for frame in c8192-l0 c16384-l0 c24576-l0 c32768-l0 c32768-l47; do
            test -f "$PV_PAGES_DIR/$frame.pt"
        done
        manifest="$here/../../baselines/kunlun_p800/qwen3-30b-20261229/shared-assets.sha256"
        (cd "$PV_PAGES_DIR" && sed -n 's|  pages/|  |p' "$manifest" | sha256sum --check -)
        mounts+=(-v "$PV_PAGES_DIR:/pages:ro")
        args=(attention_boundary.py --verify) ;;
    *) echo "Use timing or boundary. For XProfiler use replay.sh profile with a fresh directory." >&2
       exit 2 ;;
esac

here=$(cd "$(dirname "$0")" && pwd)
source "$here/runtime.sh"
source "$here/device.sh"
: "${P800_TAIL_FIXTURES:?Set P800_TAIL_FIXTURES to the shared tail input directory}"
p800_verify_environment --tail-fixtures "$P800_TAIL_FIXTURES"
if [[ ! -e "$run" ]]; then bash "$here/replay.sh" prepare "$run"; fi
python3 "$here/stage.py" --check "$run"
cd "$run"
test ! -e profile-only
python3 "$here/check_attention.py" before-tail
if [[ "$mode" == timing ]]; then
    # The old binary is an isolated numerical control. Never select it in vLLM.
    stock="$here/../../baselines/kunlun_p800/qwen3-30b-20261211/native/long_variant/p800_history_640_depth3.xpubin"
    printf '%s  %s\n' 9c173181dcf7bf0170a0f73b77e68204ceeb4c900d0cb25433ddefbd245aec55 "$stock" | sha256sum --check -
    mounts+=(-v "$stock:/control.xpubin:ro")
fi
name="p800-tail-$(date +%s)-$$"
trap 'docker stop --time 5 "$name" >/dev/null 2>&1 || true' EXIT
timeout --kill-after=12s "${P800_TIMEOUT_SECONDS:-600}s" docker run --rm --name "$name" \
    --pull=never --network none --ipc=private --shm-size=2g \
    --ulimit core=0:0 --device="$P800_DEVICE" --device=/dev/xpuctrl -w /probe \
    "${mounts[@]}" -v "$PWD:/probe:rw" -v "$P800_FLAGTREE_DIR:/flagtree:ro" -v "$P800_TAIL_FIXTURES:/input:ro" \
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
        python -u "$@"
        if [[ "$1" == attention_boundary.py ]]; then
            exec python -u "$@" --tail --layer 47
        fi
    ' _ "${args[@]}" 2>&1 | tee "tail-$mode.log"
