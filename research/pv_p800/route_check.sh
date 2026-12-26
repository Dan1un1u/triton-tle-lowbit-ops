#!/usr/bin/env bash
# Add observers only to a copy of the driver. Never take timing results from here.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PV_BENCH=$(cd "$here/../../benchmarks/kunlun_p800" && pwd)
d=$(realpath "$1")
python3 "$PV_BENCH/stage.py" --check "$d"
python3 "$here/route_check.py" "$d"
sed -e 's#^here=.*#here=$PV_BENCH#' \
    -e 's#/probe/model_timeline.py#/probe/route_probe.py#' \
    "$PV_BENCH/run_arm.sh" > "$d/route_arm.sh"
bash "$d/route_arm.sh" "$d" portable drift-routes 1 diagnostic
