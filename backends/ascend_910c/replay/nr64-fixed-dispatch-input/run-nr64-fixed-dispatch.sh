#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
report=$(realpath -- "${1:?report directory required}")
[[ "$report" == "$project/reports/quant-attention-resume-"* ]]
test -f "$project/.flagos-qwen3-int8"
test "$(cat "$report/nr64-signed-weight/exit-status")" = 0
name=nr64-fixed-dispatch

container="flagos-$(basename "$report")-$name"
cid="$report/$name-container.cid"
result="$report/$name"
mkdir "$result"

cleanup() {
    local status=$?
    if [[ -s "$cid" ]]; then
        docker stop --time 15 "$(cat "$cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >"$result/exit-status"
}
trap cleanup EXIT

exec 9>"$project/logs/ascend-baselines.lock"
flock -n 9
npu-smi info -t proc-mem -i 0 -c 0 | grep -F 'No process in device.'

image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{index .Config.Labels "flagos.project"}}' "$image") == qwen3-int8-2507 ]]
docker image inspect --format '{{.Id}}' "$image" >"$result/image-id"
[[ $(cat "$result/image-id") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]

mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
        -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

timeout --kill-after=20s 900s docker run --rm --pull=never --network none --ipc=private --shm-size=4g \
    --name "$container" --cidfile "$cid" --label flagos.project=qwen3-int8-2507 \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/cache \
    "${mounts[@]}" -v "$report/input:/input:ro" \
    -v "$report/nr64-public-rounding-check/package:/candidate:ro" \
    -v "$report/nr64-public-fp16-scale-input:/previous-trial:ro" \
    -v "$report/$name-input:/variant:ro" -v "$result:/result" \
    -w /candidate --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    for env_script in /usr/local/Ascend/cann-9.0.0/set_env.sh /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [[ -f "$env_script" ]]; then source "$env_script"; break; fi
    done
    export PYTHONPATH="/candidate:/input:/previous-trial:/opt/flagos-flagtree${PYTHONPATH:+:$PYTHONPATH}"
    python3 -u /variant/verify_dispatch.py --out /result/evidence
'
