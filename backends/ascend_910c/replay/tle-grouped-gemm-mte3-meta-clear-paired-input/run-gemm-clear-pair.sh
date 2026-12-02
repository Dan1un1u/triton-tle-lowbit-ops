#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
arm=$2
selection_sha=$3
smoke_sha=$4
metadata_sha=$5
clear_tile=$6
[[ "$arm" == direct || "$arm" == wide ]]
[[ "$selection_sha" =~ ^[a-f0-9]{64}$ && "$smoke_sha" =~ ^[a-f0-9]{64}$ ]]
name=tle-grouped-gemm-mte3-meta-clear-paired
input="$root/$name-input"
output="$root/$name"
full="$root/tle-grouped-gemm-mte3-wide-full"
full_input="$root/tle-grouped-gemm-mte3-wide-full-input"
base_input="$root/tle-grouped-gemm-live-route-v2-input"
build="$root/tle-grouped-gemm-mte3-wide-build"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
meta="$root/tle-grouped-gemm-mte3-fused-meta"
clear="$root/tle-grouped-gemm-mte3-meta-clear"
test "$(cat "$meta/exit-status")" = 0
test "$(cat "$clear/exit-status")" = 0
printf '%s  %s\n' "$metadata_sha" "$clear/report.json" | sha256sum --strict --quiet -c -
python3 - "$clear/report.json" "$clear_tile" <<'CHECK_META'
import json
import sys
d = json.load(open(sys.argv[1]))
assert d["completed"]
tiles = d["prepared_zero_verified_tiles"]
win = min(tiles, key=lambda tile: d["median_us"][f"tle_clear_{tile}"])
assert win == int(sys.argv[2])
name = f"tle_clear_{win}"
assert d["median_us"][name] < d["median_us"]["tle_separate_clear"]
assert max(d["relative_l2_to_independent_pytorch"][name].values()) < 0.01
CHECK_META
test "$(cat "$full/exit-status")" = 0
test "$(cat "$build/exit-status")" = 0
(cd "$build" && sha256sum --strict --quiet -c result-sha256.txt)
printf '%s  %s\n' "$selection_sha" "$full/report.json" "$smoke_sha" "$full/smoke-report.json" | sha256sum --strict --quiet -c -
python3 - "$full/report.json" "$full/smoke-report.json" "$arm" <<'CHECK_SELECTION'
import json
import sys
from pathlib import Path

report, smoke = [json.loads(Path(path).read_bytes()) for path in sys.argv[1:3]]
assert report["completed"] and smoke["completed"]
arms = smoke["passed_arms"]
arm = min(arms, key=lambda name: report["median_us"]["tle_atomic_" + name])
assert arm == sys.argv[3]
assert report["relative_l2_to_fp32_weighted_reference"]["tle_atomic_" + arm] < 0.01
CHECK_SELECTION

mkdir "$output"
cleanup() {
    local status=$?
    if [[ -s "$output/container.cid" ]]; then
        docker stop --time 10 "$(cat "$output/container.cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" > "$output/exit-status"
}
trap cleanup EXIT
exec 9>"$project/logs/ascend-baselines.lock"
flock -w 900 9
npu-smi info -t proc-mem -i 0 -c 0 | grep -F 'No process in device.'

mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

timeout --kill-after=15s 850s docker run --rm --pull=never --network none --ipc=private --shm-size=4g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$input:/variant:ro" -v "$meta-input:/meta-input:ro" -v "$clear-input:/clear-input:ro" -v "$full_input:/full-input:ro" -v "$build:/compiled:ro" -v "$base_input:/base-input:ro" \
    -v "$output:/result" -v "$project/models:/models:ro" --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/opt/flagos-flagtree:/clear-input:/meta-input:/full-input:/base-input${PYTHONPATH:+:$PYTHONPATH}"
    export TRITON_CACHE_DIR=/result/triton-cache
    python3 -u /variant/bench_gemm_clear_pair.py --int8-checkpoint /models/int8 --float-checkpoint /models/float \
        --output /result/report.json --arm "$1" --selection-sha256 "$2" --smoke-sha256 "$3" --metadata-sha256 "$4" --clear-tile "$5"
' _ "$arm" "$selection_sha" "$smoke_sha" "$metadata_sha" "$clear_tile" > "$output/worker.log" 2>&1
test -s "$output/report.json"
