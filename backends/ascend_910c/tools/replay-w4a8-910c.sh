#!/bin/bash
set -euo pipefail
project=$(realpath -- "$1")
result=$(realpath -m -- "$2")
experiment="$project/experiments/rmsnorm_w4stages_20261201.Gwsr78"
previous="$project/experiments/rmsnorm_projection_20261130"
image=local/flagos-qwen3-int8:ascend-tle-2507
[[ -f "$project/.flagos-qwen3-int8" && -f "$experiment/bench_stages.py" && -d "$previous/fixtures" ]]
[[ $(docker image inspect "$image" -f '{{.Id}}') == sha256:d85ebcfe29b6bbb0995ca7d0848681fdac74caa9300f27efefec894e7cb128bc ]]
npu-smi info -t proc-mem -i 1 -c 0 | grep -F 'No process in device.' >/dev/null
umask 077
mkdir -- "$result"
cp -a --reflink=auto -- "$experiment/." "$result/"
timeout --kill-after=12s 240s docker run --rm --runtime=ascend --pull=never --network none --ipc=private \
  --name "flagos-910c-migration-w4-$(basename "$result")" --label flagos.project=qwen3-int8-2507 \
  -e ASCEND_VISIBLE_DEVICES=2 -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e TASK_QUEUE_ENABLE=1 \
  -e TRITON_CACHE_DIR=/experiment/triton_cache -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$result:/experiment" -v "$previous:/previous:ro" -w /experiment --entrypoint python3 "$image" -u \
  bench_stages.py --fixtures /previous/fixtures --input-weight /previous/q.bf16.bin --input-weight-dtype bfloat16 \
  --post-weight /previous/gate.bf16.bin --post-weight-dtype bfloat16 --warmup 40 --samples 15 --calls 96 \
  --output /experiment/migration-w4a8-stages.json
python3 - "$result/migration-w4a8-stages.json" <<'FLAGOS_W4_SUMMARY'
import json
import sys
with open(sys.argv[1]) as source:
    report = json.load(source)
assert report["passed"] is True
print("W4A8 reference and graph replay passed; cases =", len(report["cases"]))
FLAGOS_W4_SUMMARY
