#!/usr/bin/env bash
# Run after formal replay, on that checkout and device. XProfiler only runs
# in the isolated wave passes. No edits to code that the model loads.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# Optional diagnostic tools directory for evaluating a previous checkout.
tools=${PV_TOOLROOT:-$here}
bench=$(cd "$here/../../benchmarks/kunlun_p800" && pwd)
trial=$(realpath "$1")
mode=${2:-all}
stem=p800_history_640_depth3
[[ $mode == all || $mode == build || $mode == run ]]
if [[ $mode != run ]]; then
    python3 "$tools/clock_build.py" "$trial" --drain
    bash "$bench/build_native.sh" "$trial" p800_pv_clocked
    bash "$here/lab.sh" asm "$trial" "$stem"
    python3 "$tools/asm_summary.py" "$trial/assembly.json" "main=$trial"
    cp "$tools/role_times.py" "$trial/timed_operators.py"
    cp "$tools/trace_waves.py" "$trial/profile_tasks.py"
fi
if [[ $mode != build ]]; then
    export P800_TIMEOUT_SECONDS=1800
    bash "$here/lab.sh" run "$trial" timed_operators.py --out roles-fenced.json
    for layer in 144 191; do
        trace="pair-$layer"
        [[ ! -e $trial/traces/$trace.device.json ]]
        PV_TRACE=$trace bash "$here/lab.sh" profile "$trial" profile_tasks.py "$layer"
        python3 "$tools/trace_union.py" "$trial/traces/$trace.device.json" "$trial/waves-$layer.json"
    done
fi
