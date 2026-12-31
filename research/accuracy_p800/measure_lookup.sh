#!/usr/bin/env bash
# Use only when auxiliary jobs on the host have finished.
set -euo pipefail
umask 077
if (( $# != 6 )); then
    echo "usage: measure_lookup.sh T VARIANT_CHECKOUT QUALITY_TRIAL NEW_DIR BF16 W8A8" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
arm=$1
b=$(realpath -e "$2/benchmarks/kunlun_p800")
quality=$(realpath -e "$3")
run=$(realpath -m "$4")
bf=$(realpath -e "$5")
w8=$(realpath -e "$6")
[[ "$arm" == T ]]
test ! -e "$run"
bash "$b/replay.sh" prepare "$run"
python3 -B - "$here" "$arm" "$quality" "$run" <<'PY'
import json,os,sys
from pathlib import Path
here,arm,quality,run=sys.argv[1:]
trial=json.loads((Path(quality)/"results/study.json").read_bytes())
expected=json.loads((Path(here)/"evidence/interpolation_builds.json").read_bytes())[arm]
build=json.loads((Path(run)/"k640-build.json").read_bytes())
assert trial["completed"] and trial["config"]["arms"]==arm and len(trial["samples"])==48
assert trial["config"]["indices"]==json.loads((Path(here)/"dev48.json").read_bytes())
assert trial["device_uuid"]==os.environ["P800_UUID"]
assert trial["binaries"]==expected["binaries"]=={k:build[k] for k in ("early","binary","sampler")}
assert all(v==build["sources"][Path(key).name] for key,v in expected["files"].items())
print("CHECKED_BUILD",arm)
PY
bash "$b/tail.sh" timing "$run"
bash "$b/tail.sh" boundary "$run"
echo "STEP-accepted-$arm"
P800_MOE_SCALE_AUDIT=1 bash "$b/replay.sh" custom "$run" 9 --bf16-json "$bf/results/official-hot-bf16.json"
python3 -B "$b/verify_release.py" --bf16 "$bf" --w8a8 "$w8" --custom "$run" --boundary > "$run/verified-lookup.json"
echo "STEP-measured-$arm"
