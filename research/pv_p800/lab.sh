#!/usr/bin/env bash
# Use an unprivileged disposable offline container with the handoff image.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bench=$(cd "$here/../../benchmarks/kunlun_p800" && pwd)
source "$bench/runtime.sh"
action=$1
trial=$(realpath -m "$2")
shift 2
case $action in
prepare)
    bash "$bench/replay.sh" prepare "$trial"
    cp "$here"/*.py "$here"/*.xpu "$trial/"
    if [[ -d "$here/include" ]]; then cp "$here"/include/*.hpp "$trial/"; fi
    if (( $# )); then bash "$bench/build_native.sh" "$trial" "$@"; fi
    exit ;;
asm)
    docker run --rm --pull=never --network none -v "$trial:/probe:rw" -w /probe \
        -v "$P800_FLAGTREE_DIR:/flagtree:ro" --entrypoint /bin/bash "$P800_IMAGE" -c '
        set -eu
        x=/flagtree/triton/backends/xpu/xpu3/bin
        export LD_LIBRARY_PATH=/flagtree/triton/backends/_xtdk_llvm19/lib:${LD_LIBRARY_PATH:-}
        "$x"/clang --version
        for stem in "$@"; do
            "$x"/clang --xpu-arch=xpu3 --xpu-device-only -x xpu -DCDNN_Inst_Is_Used -O2 -S "$stem.xpu" -o "$stem.s"
            "$x"/llvm-readelf -S "$stem.o" > "$stem.sections"
            # Cross-check the compiler invocation against the original
            # object. The bundled objdump may lack the XPU disassembler.
            "$x"/clang --xpu-arch=xpu3 --xpu-device-only -x xpu -DCDNN_Inst_Is_Used -O2 -c "$stem.xpu" -o "$stem.audit.o"
            "$x/xpu3-elfconv-triton" "$stem.audit.o" "$stem.audit.xpubin" "$x"
            target="$stem.xpubin"
            if [ -e long_variant/"$stem.xpubin" ]; then target=long_variant/"$stem.xpubin"; fi
            cmp "$target" "$stem.audit.xpubin"
            echo "Checked original loadable binary for $stem"
            "$x"/llvm-objdump -d --triple=xpu3 "$stem.o" > "$stem.disasm" 2>"$stem.objdump-status" || echo "No XPU disassembler, kept XCC assembly + exact object check"
            "$x"/clang --version > "$stem.version"
        done' _ "$@"
    exit ;;
cpu|run|profile) ;;
*) echo "Usage: lab.sh prepare|asm|cpu|run|profile DIR [KERNEL... | SCRIPT ARGS...]" >&2; exit 2 ;;
esac
python3 "$bench/stage.py" --check "$trial"
p800_verify_environment --tail-fixtures "$P800_TAIL_FIXTURES"
trace=0
devices=()
if [[ -n ${PV_PAGES_DIR:-} ]]; then devices+=(-v "$PV_PAGES_DIR:/pages:ro"); fi
entry=(--entrypoint /bin/bash "$P800_IMAGE" -c)
if [[ -n ${PV_TABLES:-} ]]; then devices+=(-v "$PV_TABLES:/tables:ro"); fi
if [[ -n ${PV_STATES:-} ]]; then devices+=(-v "$PV_STATES:/states:ro"); fi
if [[ $action != cpu ]]; then
    source "$bench/device.sh"
    devices+=(--device="$P800_DEVICE" --device=/dev/xpuctrl -e "P800_EXPECTED_UUID=$uuid")
fi
if [[ $action == profile ]]; then
    trace=1
    case ${PV_TRACE_METRICS:-engine} in
        engine) metrics=(--sdnn-trace --sdma-trace --sampling-interval=5000) ;;
        memory) metrics=(--bandwidth --cache-trace --sampling-interval=100000) ;;
        traffic) metrics=(--bandwidth --sampling-interval=100000) ;;
        *) echo "Unknown PV_TRACE_METRICS" >&2; exit 2 ;;
    esac
    entry=(--entrypoint /usr/local/xprofiler/bin/xprofiler "$P800_IMAGE"
        --xpu=0 --xputx "${metrics[@]}" --resolution-interval=1000 --socket-path=/tmp/
        --export-profile="/probe/traces/${PV_TRACE:-lab}.device.json" /bin/bash -c)
fi
name="p800-pv-$(date +%s)-$$"
trap 'docker stop --time 5 "$name" >/dev/null 2>&1 || true' EXIT
timeout --kill-after=15s "${P800_TIMEOUT_SECONDS:-900}s" docker run --rm --name "$name" \
    --pull=never --network none --ipc=private --shm-size=2g --ulimit core=0:0 "${devices[@]}" \
    -v "$trial:/probe:rw" -v "$P800_FLAGTREE_DIR:/flagtree:ro" -v "$P800_TAIL_FIXTURES:/input:ro" \
    -w /probe -e "TRITON_STORE_BINARY_ONLY=${TRITON_STORE_BINARY_ONLY:-1}" -e TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=0 -e CUDA_VISIBLE_DEVICES=0 \
    -e XPU_USE_DEFAULT_CTX=1 -e XMLIR_FORCE_USE_XPU_GRAPH=1 -e XPU_EVENT_KL3_ENABLE=1 \
    -e XPU_ENABLE_PROFILER_TRACING="$trace" -e XPROFILER_PYBIND_DISABLE_DEVICES=0 -e XPU_CUPTI_ENABLE_DEVICE=0 -e XMLIR_MATMUL_FAST_MODE=0 \
    -e TRITON_XPU_TARGET_BACKEND=xpu -e TRITONXPU_PER_OP_DECISION=0 \
    -e "VERIFY_ALL_AGAINST_FIRST=${VERIFY_ALL_AGAINST_FIRST:-}" \
    -e FLAGOS_P800_DECODE_QK_BATCH4=1 -e FLAGOS_P800_PACK_DECODE_QKV=1 \
    -e FLAGOS_P800_NATIVE_DECODE_QK=1 -e FLAGOS_P800_INT8_SDNN=1 \
    -e FLAGOS_P800_DECODE_VECTOR_OPERAND=1 -e FLAGOS_P800_FOLD_DECODE_V=1 \
    -e FLAGOS_P800_FAST_DECODE_SOFTMAX=1 -e P800_PAIR_COUNT=224 -e OMP_NUM_THREADS=6 \
    "${entry[@]}" '
        set -euo pipefail
        export PATH=/root/miniconda/envs/python310_torch29_cuda/bin:$PATH
        export PYTHONPATH=/flagtree:/probe/shared:/probe
        export TRITON_CACHE_DIR=/probe/cache/triton
        if [[ -n ${P800_EXPECTED_UUID:-} ]]; then
            xpu-smi -L | grep -E "^XPU[[:space:]]+0:" | grep -F -- "(UUID: $P800_EXPECTED_UUID)"
        fi
        exec python -B -u "$@"
    ' _ "$@"
