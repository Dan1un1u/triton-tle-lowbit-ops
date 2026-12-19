#!/usr/bin/env bash
set -euo pipefail
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
src=${PV_SOURCE:-$root/reports/pvshare-PQSdSMCb/repo}
data=${PV_INPUTS:-$root/reports/pvnext-sn7iilhe-capture}
export PATH=/usr/local/corex/bin:$PATH LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex/lib:${LD_LIBRARY_PATH:-}
die=${PV_DIE:-2}
[[ "$die" =~ ^[0-9]+$ ]]
ixsmi -i "$die" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, 'NR==1 && $1+0<128 && $2+0==0 {ok=1} END {exit !ok}'
entry=online
case "${1:-}" in
  range) entry=range_check; shift;;
  ablate) entry=ablate; shift;;
  verify) entry=verify_online; shift;;
  layout) entry=layout_check; shift;;
  boundary) entry=full_boundary; shift;;
  causality) entry=causality; shift;;
esac
test -f "$src/qwen3_int8/t150_prefill_attention.py"
test -d "$data"
args=(-e PV_ENTRY="$entry" -e PV_STRESS="${PV_STRESS:-3}")
if [[ ${PV_DUMP:-} ]]; then mkdir -p "$PWD/dump"; args+=(-v "$PWD/dump:/dump" -e PV_DUMP=/dump); fi
docker run "${args[@]}" -e PV_REPS="${PV_REPS:-8}" -e PV_VERBOSE="${PV_VERBOSE:-}" --rm --network none --pull=never --privileged --shm-size 4g \
  -v "$src:/work:ro" -v "$data:/fixtures:ro" -v "$PWD:/job:ro" \
  -v "$root/baselines/qwen3-30b-tiangai150-20261204/overlay/site:/vllm-stack:ro" \
  -e CUDA_VISIBLE_DEVICES="$die" -e USE_FLAGGEMS=0 -e USE_FLAGTUNE=0 -e FLAGTREE_BACKEND=iluvatar \
  -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 --entrypoint /bin/bash f7ca2198aa97 \
  -lc 'export PYTHONPATH=/vllm-stack:/work/qwen3_int8:/work:/job:$PYTHONPATH;exec python3 -u "/job/$PV_ENTRY.py" "$@"' test "$@" | tee "$entry.log"
