#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${FLAGOS_S5000_ROOT:-/data/flagos-qwen3-s5000}
fixtures=$(realpath "${PV_FIXTURES:-$root/reports/official-v028-prefill-fixtures-1796414322}")
test -r "$fixtures/prefill-kv32768-layer47.pt"
image=$(python3 -c 'import json;print(json.load(open("backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json"))["image"]["id"])')
work=$(realpath "${PV_SCRATCH:-..}")
docker run --rm --pull=never --network none --cpus 6 --shm-size=4g \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
  -v "$fixtures:/fixtures:ro" -v "$PWD:/repo:ro" -v "$work:/work" \
  -w /repo/research/s5000_pv --entrypoint python3 "$image" -u "$@"
