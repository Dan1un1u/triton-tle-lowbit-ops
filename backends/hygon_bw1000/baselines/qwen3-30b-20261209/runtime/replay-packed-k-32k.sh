#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export BW1000_PAGE_DECODE=1 BW1000_FUSED_DECODE_O=1 BW1000_O_QUANT_WARPS=4 BW1000_FUSED_DECODE_QUERY=0
bash ./run-graph-probe.sh replay-packed-k /work/replay_decode_load_ab.py \
  --mode packed_k --rounds "${1:-5}" --recipe /work/prefill-r18-qkv-closed-recipe.json \
  --out /work/replay-packed-k-verification.json
