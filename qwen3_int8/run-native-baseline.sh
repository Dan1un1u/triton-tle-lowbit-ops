#!/usr/bin/env bash
set -euo pipefail

root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
source_tree=$1
tag=$2
mode=$3
shift 3
[[ "$tag" =~ ^[a-z0-9-]+$ ]] || exit 2
out="$root/reports/$tag"
job="flagos-t150-$tag"
test -r "$source_tree/qwen3_int8/bench_vllm_graph_32k.py"
mkdir -p "$out"

case "$mode" in
  bench)
    command=(python3 /work/qwen3_int8/bench_vllm_graph_32k.py --model /models/int8
      --tokenizer /models/float --trajectory /bench-data/trajectory.json --arm w8a8
      --compile-mode 0 --kv-blocks 258 --output /reports/requests.json "$@")
    ;;
  verify) command=(python3 -m qwen3_int8.validate_t150_portable "$@") ;;
  moe) command=(python3 -m qwen3_int8.bench_t150_moe "$@") ;;
  dense) command=(python3 -m qwen3_int8.bench_t150_dense_prefill "$@") ;;
  attention) command=(python3 -m quant_attention.benchmark "$@") ;;
  *) exit 2 ;;
esac

runtime_env=()
for name in USE_FLAGGEMS VLLM_FL_FLAGOS_BLACKLIST FLAGOS_T150_SPECIALIZED_PREFILL FLAGOS_T150_SPECIALIZED_DECODE FLAGOS_T150_SPECIALIZED_MOE; do
  if [[ -v $name ]]; then
    runtime_env+=(--env "$name=${!name}")
  fi
done

moe_fallback_mount=()
if [[ ${USE_FLAGGEMS:-1} == 0 ]]; then
  fallback_source="$source_tree/qwen3_int8/vllm_t150_reference_ops.py"
  fallback_target=/vllm-stack/vllm_fl/dispatch/backends/reference/register_ops.py
  test -r "$fallback_source"
  moe_fallback_mount+=(--mount "type=bind,src=$fallback_source,dst=$fallback_target,readonly")
fi

docker run --rm --network none --privileged --pid host --pull=never --entrypoint /bin/bash f7652ae7496d -lc '
set -e
for die in 0 1; do
  line=$(ixsmi -i "$die" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  IFS=", " read -r memory load <<< "$line"
  if (( memory > 128 || load != 0 )); then echo "board busy $die $line"; exit 2; fi
done
'

docker run -d --pull=never --network none --privileged --pid host --shm-size 8g --name "$job" \
  --label org.flagos.task=tiangai150-portable --env CUDA_VISIBLE_DEVICES=0,1 \
  --env VLLM_PLUGINS=fl --env VLLM_HOST_IP=127.0.0.1 --env USE_FLAGTUNE=0 --env FLAGTREE_BACKEND=iluvatar \
  "${runtime_env[@]}" \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --env PYTHONUNBUFFERED=1 --env PYTHONDONTWRITEBYTECODE=1 \
  --env FLAGOS_T150_PORTABLE=0 --env FLAGOS_T150_ATTENTION=prefill-decode --env FLAGOS_T150_IXFORMER=1 \
  --env "FLAGOS_T150_PREFILL_TILE=${FLAGOS_T150_PREFILL_TILE:-32x64}" \
  --mount type=bind,src="$root/source/vllm-corex-june-overlay/site",dst=/vllm-stack,readonly \
  "${moe_fallback_mount[@]}" \
  --mount type=bind,src="$root/source/vllm-graph-vendor-attention",dst=/bench-data,readonly \
  --mount type=bind,src="$source_tree",dst=/work,readonly \
  --mount type=bind,src="$root/models/float",dst=/models/float,readonly \
  --mount type=bind,src="$root/models/w8a8-ms",dst=/models/int8,readonly \
  --mount type=bind,src="$out",dst=/reports --workdir /work --entrypoint /bin/bash f7ca2198aa97 \
  -lc 'export PYTHONPATH=/vllm-stack:/work/qwen3_int8:/work:$PYTHONPATH; exec "$@"' flagos "${command[@]}"
