#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export BW1000_PAGE_DECODE=1 BW1000_FUSED_DECODE_O=1 BW1000_O_QUANT_WARPS=4 BW1000_FUSED_DECODE_QUERY=0
bash ./run-graph-probe.sh replay-qkv-closed /work/graph_qkv_scope_check.py \
  --worker-module bw1000_scope_toggle_worker \
  --control-recipe /work/prefill-wave-token-query-recipe.json \
  --recipe /work/prefill-r18-qkv-closed-recipe.json --repeats "${1:-3}" --validate-qkv-panel \
  --out /work/replay-verification.json
