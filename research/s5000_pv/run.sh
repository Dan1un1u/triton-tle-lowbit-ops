#!/usr/bin/env bash
# Run in the same locked environment as tools/history.sh, with private scratch.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=$1
shift
[[ "$gpu" =~ ^[0-7]$ ]]
root=${FLAGOS_S5000_ROOT:-/data/flagos-qwen3-s5000}
frozen="$root/baselines/qwen3-30b-s5000-20261206"
image=$(python3 -c 'import json;print(json.load(open("backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json"))["image"]["id"])')
work=$(realpath "${PV_SCRATCH:-..}")
fixtures=$(realpath "${PV_FIXTURES:-$root/reports/official-v028-prefill-fixtures-1796414322}")
test -r "$fixtures/prefill-kv32768-layer47.pt"
mthreads-gmi -i "$gpu" -cf | grep -E "^$gpu[[:space:]]+MTT S5000.*[|]0%[[:space:]]+0MiB" || exit 75
docker run --rm --pull=never --network none --runtime=mthreads --shm-size=6g \
  -e MTHREADS_VISIBLE_DEVICES="$gpu" -e MTHREADS_DRIVER_CAPABILITIES=compute,utility -e MUSA_VISIBLE_DEVICES=0 \
  -e PV_GPU="$gpu" -e PYTHONPATH=/flagtree:/repo:/repo/backends/mthreads_s5000/tools:/repo/research/s5000_pv \
  -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/work/triton-cache -e OMP_NUM_THREADS=8 \
  -v "$frozen/overlay:/flagtree:ro" -v "$fixtures:/fixtures:ro" -v "$PWD:/repo:ro" -v "$work:/work" \
  -w /repo/research/s5000_pv --entrypoint python3 "$image" -u "$@"
