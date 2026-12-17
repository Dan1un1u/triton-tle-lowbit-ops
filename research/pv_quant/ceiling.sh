#!/usr/bin/env bash
set -euo pipefail
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
src=${PV_SOURCE:-$root/reports/pvshare-PQSdSMCb/repo}
data=${PV_INPUTS:-$root/reports/pvshare-pqsdsmcb-capture}
export PATH=/usr/local/corex/bin:$PATH LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex/lib:${LD_LIBRARY_PATH:-}
die=${PV_DIE:-2}
[[ "$die" =~ ^[0-9]+$ ]]
ixsmi -i "$die" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, 'NR==1 && $1+0<500 && $2+0==0 {ok=1} END {exit !ok}'
docker run --rm --network none --pull=never --privileged --shm-size 4g \
  -v "$src:/work:ro" -v "$data:/fixtures:ro" -v "$PWD:/job:ro" \
  -v "$root/baselines/qwen3-30b-tiangai150-20261204/overlay/site:/vllm-stack:ro" \
  -e CUDA_VISIBLE_DEVICES="$die" -e USE_FLAGGEMS=0 -e USE_FLAGTUNE=0 -e FLAGTREE_BACKEND=iluvatar \
  -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 --entrypoint /bin/bash f7ca2198aa97 \
  -lc 'export PYTHONPATH=/vllm-stack:/work/qwen3_int8:/work:/job:$PYTHONPATH;exec python3 -u /job/ceiling.py "$@"' test "$@" | tee ceiling.log
