#!/usr/bin/env bash
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=tle-decode-projection-tails-v2
input="$root/$name-input"
output="$root/$name"
bench="$root/tle-grouped-gemm-live-route-v2-input"
down_probe="$root/tle-decode-down-route-ids-input"
baseline="$root/tle-e2e-decode-down-bf16-result"
test "$(cat "$baseline/exit-status")" = 0
printf '%s  %s\n' 69fe59f7edb8e0c8629e3d1d8fdaadabd6979ee28362e1eea03d3faca4a2a91a "$baseline/report.json" | sha256sum --strict --quiet -c -
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
mkdir "$output"
cleanup() {
    local status=$?
    if [[ -s "$output/container.cid" ]]; then
        docker stop --time 10 "$(cat "$output/container.cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" > "$output/exit-status"
}
trap cleanup EXIT
exec 9>"$project/logs/ascend-baselines.lock"
flock -w 1000 9
npu-smi info -t proc-mem -i 1 -c 0 | grep -F 'No process in device.'
timeout --kill-after=15s 920s docker run --rm --runtime=ascend --pull=never --network none --ipc=private --shm-size=4g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    -e ASCEND_VISIBLE_DEVICES=2 -e ASCEND_RT_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 -e USE_FLAGGEMS=0 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$input:/variant:ro" -v "$bench:/bench:ro" -v "$down_probe:/down-probe:ro" \
    -v "$output:/result" -v "$project/models/int8:/model:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/opt/flagos-flagtree:/variant:/bench:/down-probe${PYTHONPATH:+:$PYTHONPATH}" TRITON_CACHE_DIR=/result/triton-cache
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    python3 -u /variant/bench_projection.py /result/report.json --model /model
' > "$output/worker.log" 2>&1
test -s "$output/report.json"
