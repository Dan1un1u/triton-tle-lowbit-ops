#!/bin/bash
set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
image=harbor.sourcefind.cn:5443/hcu/admin/base/custom@sha256:688d7f3941ad4438d3f147c2abeeea606104b0a3bae6feea4e9e82e17b5e5363
ref=/data/flagos-qwen3-bw1000/portable-graph-20261209-Y3ZL0R
models=/public-flash/flagos-qwen3-bw1000/models
label=$(basename "$run")
exec 9>/data/flagos-qwen3-bw1000/card7.lock
flock -w 90 9
if fuser -s /dev/dri/renderD135 /dev/dri/card8; then echo HCU7_BUSY; exit 4; fi
[ "$(cat /sys/class/drm/renderD135/device/gpu_busy_percent)" -eq 0 ]
[ "$(cat /sys/class/drm/renderD135/device/mem_info_vram_used)" -lt 67108864 ]
case_name=$1
shift
container="flagos-bw1000-$case_name-${run##*-}"
cleanup() {
    owner=$(docker inspect --format '{{index .Config.Labels "org.flagos.experiment"}}' "$container" 2>/dev/null || true)
    if [ "$owner" = "$label" ]; then docker stop -t 12 "$container" >/dev/null; fi
}
trap cleanup EXIT
trap 'exit 143' TERM
timeout --kill-after=20s 25m docker run --rm --pull=never --network none \
    --name "$container" --label "org.flagos.experiment=$label" \
    --device=/dev/kfd --device=/dev/dri/renderD135 --device=/dev/dri/card8 \
    -v /opt/hyhal:/opt/hyhal:ro -v "$run":/work -v "$ref":/frozen:ro -v "$models":/models:ro \
    --shm-size=8g --workdir /work \
    -e BW1000_FUSED_DECODE_O -e BW1000_O_QUANT_WARPS -e BW1000_PAGE_DECODE -e BW1000_FUSED_DECODE_QUERY \
    -e PYTHONPATH=/work:/frozen:/frozen/source:/frozen/baseline:/frozen/compiler -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 -e VLLM_HOST_IP=127.0.0.1 -e TRITON_CACHE_DIR=/work/triton-cache \
    -e VLLM_HCU_USE_PD_SPLIT=1 -e VLLM_HCU_USE_CUSTOM_FLASH_ATTN=1 \
    -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 -e VLLM_ROCM_MOE_PADDING=0 \
    --entrypoint python3 "$image" -u "$@"
