#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 )); then
    printf '%s\n' 'Usage: build_native.sh STAGED_RUN_DIR KERNEL_STEM [KERNEL_STEM ...]' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
source "$here/runtime.sh"
trial=$(cd "$1" && pwd)
python3 "$here/stage.py" --check "$trial"
p800_verify_environment
shift
for stem in "$@"; do
    [[ "$stem" =~ ^[a-zA-Z0-9_]+$ ]] && test -f "$trial/$stem.xpu"
done
docker run --rm --pull=never --network none \
    -v "$trial:/probe:rw" -v "$P800_FLAGTREE_DIR:/flagtree:ro" -w /probe \
    --entrypoint /bin/bash "$P800_IMAGE" -c '
    set -euo pipefail
    x=/flagtree/triton/backends/xpu/xpu3/bin
    export LD_LIBRARY_PATH=/flagtree/triton/backends/_xtdk_llvm19/lib:${LD_LIBRARY_PATH:-}
    for stem in "$@"; do
        "$x/clang" --xpu-arch=xpu3 --xpu-device-only -x xpu -DCDNN_Inst_Is_Used -O2 -c "$stem.xpu" -o "$stem.o"
        output="$stem.xpubin"
        if [[ "$stem" == p800_history_640_depth3 || -f "long_variant/$output" ]]; then output="long_variant/$output"; fi
        "$x/xpu3-elfconv-triton" "$stem.o" "$output" "$x"
        sha256sum "$output"
    done
' native "$@"
# All three files must come from the same invocation to stamp this build.
if [[ " $* " == *" p800_history_640_depth3 "* &&
      " $* " == *" p800_critical_early_kv "* && " $* " == *" px_sample_pipe "* ]]; then
    (cd "$trial" && python3 "$here/check_attention.py" built)
fi
