#!/usr/bin/env bash
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=tle-e2e-reference
input="$root/$name-input"
output="$root/$name"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
mkdir "$output"
cleanup() {
    local status=$?
    if [[ -s "$output/container.cid" ]]; then
        docker stop --time 12 "$(cat "$output/container.cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" > "$output/exit-status"
}
trap cleanup EXIT
exec 9>"$project/logs/ascend-baselines.lock"
flock -w 1000 9
for device in 0 1; do
    npu-smi info -t proc-mem -i 0 -c "$device" | grep -F 'No process in device.'
done
mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi
sha256sum "$input"/*.py "$input"/*.sh "$project"/models/{float,int8}/{config.json,model.safetensors.index.json} > "$output/inputs.sha256"
timeout --kill-after=20s 1600s docker run --rm --pull=never --network none --ipc=private --shm-size=8g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e USE_FLAGGEMS=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -v "$input:/variant:ro" -v "$output:/result" -v "$project/models:/models:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/opt/flagos-flagtree:/variant${PYTHONPATH:+:$PYTHONPATH}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    export VLLM_HOST_IP=127.0.0.1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
    export VLLM_PLUGINS=ascend FLAGOS_DECODE_PREFIX=0
    for model in bf16 w8a8; do
        export VLLM_CACHE_ROOT="/result/vllm-cache-$model" TORCHINDUCTOR_CACHE_DIR="/result/inductor-$model"
        export TRITON_CACHE_DIR="/result/triton-$model"
        python3 -u /variant/bench_reference.py "/result/$model.json" --model "$model" --rounds 5 > "/result/$model.log" 2>&1
        grep -m 1 "Replaying aclgraph" "/result/$model.log" > "/result/$model-aclgraph.txt"
    done
' >"$output/worker.log" 2>&1
test -s "$output/bf16.json"
test -s "$output/w8a8.json"
