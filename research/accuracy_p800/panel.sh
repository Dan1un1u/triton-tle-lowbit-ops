#!/usr/bin/env bash
# Data preparation only. This process cannot see the accelerator.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
bench="$here/../../benchmarks/kunlun_p800"
source "$bench/runtime.sh"
qa=$(realpath -e -- "$1")
old=$(realpath -e -- "$2")
mkdir -- "$3"
out=$(realpath -e -- "$3")
model="$P800_MODEL_DIR/Qwen3-30B-A3B-Instruct-2507"
p800_verify_environment --model-config "$model/config.json" --precision bf16
# Change the accepted seed range only. Keep scoring and templates as shipped.
sed 's/1_000_000 <= i < 1_000_096/2_000_000 <= i < 2_000_252/' \
    "$bench/evaluation/lookup.py" > "$out/fresh_lookup.py"
docker run --rm --network none --pull=never --user "$(id -u):$(id -g)" \
    -v "$bench/evaluation:/assessment:ro" -v "$here:/study:ro" -v "$model:/model:ro" \
    -v "$qa:/assets:ro" -v "$old:/old:ro" -v "$out:/out:rw" \
    -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e RAYON_NUM_THREADS=4 -e OMP_NUM_THREADS=2 \
    -e PYTHONPATH=/assessment:/out \
    --entrypoint /root/miniconda/envs/python310_torch29_cuda/bin/python "$P800_IMAGE" \
    -B /study/unseen.py

if [[ -f "$here/lock.json" ]]; then
    PYTHONPATH="$here:$bench/evaluation" python3 -B -c 'from pathlib import Path; import sys, unseen; unseen.validate_unseen(Path(sys.argv[1]))' "$out"
fi
