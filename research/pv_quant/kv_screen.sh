#!/usr/bin/env bash
# PV_CAL and PV_INPUTS are separate raw projected-V traces from orbit_capture.sh.
set -euo pipefail
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
: "${PV_CAL:?}" "${PV_INPUTS:?}" "${PV_DIE:?}" "${PV_SOURCE:?}"
test -f "$PV_SOURCE/qwen3_int8/t150_prefill_attention.py"
: "${PV_TABLES:?}"
for dir in "$PV_CAL" "$PV_INPUTS"; do test -s "$dir/pv-32768-1-47.pt"; done
[[ "$PV_DIE" =~ ^[0-9]+$ ]]
ixsmi -i "$PV_DIE" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, 'NR==1 && $1+0<128 && $2+0==0 {ok=1} END {exit !ok}'
entry=kv_screen
if [[ $1 == block_screen || $1 == decode_cost ]]; then entry=$1;shift;fi
if [[ $1 == signed_bench ]]; then entry=signed_bench;shift;fi
if [[ $1 == pinned || $1 == residual || $1 == signed ]]; then entry=transfer;fi
if [[ $1 == writer ]]; then entry=direct_writer;shift;fi
if [[ $1 == direct ]]; then entry=direct_verify;shift;fi
if [[ $1 == decode ]]; then entry=kv_decode_verify;shift;fi
if [[ $1 == verify ]]; then entry=kv_verify;shift;fi
extra=()
if [[ $entry == signed_bench ]]; then extra=(--workdir /work -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True); fi
docker run "${extra[@]}" -v "$PV_TABLES:/kv:ro" -e KV_ENTRY="$entry" --rm --network none --pull=never --privileged --shm-size 4g \
  -v "$PV_SOURCE:/work:ro" -v "$PV_CAL:/cal:ro" -v "$PV_INPUTS:/fixtures:ro" -v "$PWD:/job:ro" \
  -v "$root/baselines/qwen3-30b-tiangai150-20261204/overlay/site:/vllm-stack:ro" \
  -e CUDA_VISIBLE_DEVICES="$PV_DIE" -e USE_FLAGGEMS=0 -e USE_FLAGTUNE=0 -e FLAGTREE_BACKEND=iluvatar \
  -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 --entrypoint /bin/bash f7ca2198aa97 \
  -lc 'export PYTHONPATH=/vllm-stack:/work/qwen3_int8:/work:/job:$PYTHONPATH;exec python3 -B -u "/job/$KV_ENTRY.py" "$@"' test "$@"
