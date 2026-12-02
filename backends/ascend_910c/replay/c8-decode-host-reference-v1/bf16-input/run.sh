#!/usr/bin/env bash
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=c8-decode-host-reference-v1-bf16-$FLAGOS_FIXED_PHASE
input="$root/c8-decode-host-reference-v1/bf16-input"
output="$root/c8-decode-host-reference-v1/bf16-$FLAGOS_FIXED_PHASE"
code="$root/tle-e2e-decode-profile-input"
prefix="$root/cann-moe-decode-prefix-vllm-input"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
test -s "$code/e2e_bench_common.py"
test -s "$prefix/decode_prefix_worker.py"
mkdir "$output"
cleanup() {
    local status=$?
    for mode in default; do
        if [[ -s "$output/$mode/container.cid" ]]; then
            docker stop --time 12 "$(cat "$output/$mode/container.cid")" >/dev/null 2>&1 || true
        fi
    done
    printf '%s\n' "$status" > "$output/exit-status"
}
trap cleanup EXIT
exec 9>"$project/logs/ascend-baselines.lock"
flock -w 1600 9
for device in 0 1; do
    npu-smi info -t proc-mem -i 1 -c "$device" | grep -F 'No process in device.'
done
for mode in default; do
    arm_output="$output/$mode"
    mkdir "$arm_output"
timeout --kill-after=20s 1800s docker run --rm --runtime=ascend --pull=never --network none --ipc=private --shm-size=8g \
    --cidfile "$arm_output/container.cid" --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name-$mode" \
    -e TASK_QUEUE_ENABLE=0 -e ASCEND_VISIBLE_DEVICES=2,3 -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e USE_FLAGGEMS=0 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e FLAGOS_FIXED_PHASE -e FLAGOS_DECODE_ARM=bf16 -e FLAGOS_DECODE_PREFIX=0 -e FLAGOS_PREFILL_CHUNK=32768 \
    -v "$project/models:/models:ro" -v "$code:/tracecode:ro" -v "$prefix:/prefix:ro" \
    -v "$root/c8-decode-host-reference-v1/trajectory:/fixed-trajectory:$FLAGOS_FIXED_ACCESS" -v "$input:/variant:ro" -v "$arm_output:/result" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/variant:/tracecode:/prefix:/opt/flagos-flagtree${PYTHONPATH:+:$PYTHONPATH}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    export VLLM_HOST_IP=127.0.0.1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
    export VLLM_PLUGINS=ascend VLLM_ENGINE_ITERATION_TIMEOUT_S=300
    export VLLM_CACHE_ROOT=/result/vllm-cache TORCHINDUCTOR_CACHE_DIR=/result/inductor TRITON_CACHE_DIR=/result/cache
    case "$1" in
        default) ;;
        aiv) export HCCL_OP_EXPANSION_MODE=AIV ;;
        *) exit 64 ;;
    esac
    export FLAGOS_TEST_COMM_MODE="$1"
    python3 -u /variant/bench_fixed_decode_bf16.py /result/bf16.json "$FLAGOS_FIXED_PHASE"
' _ "$mode" > "$arm_output/worker.log" 2>&1
test -s "$arm_output/bf16.json"
grep -m 1 'Replaying aclgraph' "$arm_output/worker.log" > "$arm_output/aclgraph.txt"
done
