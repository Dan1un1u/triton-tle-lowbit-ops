#!/usr/bin/env bash
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=profile-32k-prefill-down-fp16-handoff-probe-v1
input="$root/$name-input"
output="$root/$name"
attribution="$root/tle-e2e-decode-attribution"
bench="$root/tle-grouped-gemm-live-route-v2-input"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
test "$(cat "$attribution/exit-status")" = 0
test -s "$attribution/report.json"
column="$root/profile-32k-down-column-major-build-v1"
resident="$root/profile-32k-prefill-down-b-residency-build-v2"
half="$root/profile-32k-prefill-down-fp16-handoff-build-v1"
for d in "$column" "$resident" "$half";do test "$(cat "$d/exit-status")" = 0;done
printf '%s  %s\n' b127adb4195bac02e7f48a2a8d750cb430c6bf3b21d80a3bfe6dc0ae5a610d1b "$half/half.o" | sha256sum -c --status
printf '%s  %s\n' a85a16b3a9738358051ffae5422286e384aaf5d404fd1baf03ab8486d09e3220 "$column/column-32.o" af52af2b3639a3b344b70faa0a78071b7a4c383c03a9af5fe29be09c2c9a4777 "$resident/resident.o" | sha256sum -c --status
mkdir "$output"
cleanup() {
    local status=$?
    if [[ -s "$output/container.cid" ]]; then
        docker stop --time 10 "$(cat "$output/container.cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" > "$output/exit-status"
}
trap cleanup EXIT
exec 9>"$project/logs/ascend-qk-bench-device4.lock"
flock -w 1000 9
npu-smi info -t proc-mem -i 2 -c 0 | grep -F 'No process in device.'
mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi
timeout --kill-after=15s 450s docker run --rm --runtime=ascend --pull=never --network none --ipc=private --shm-size=4g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    -e ASCEND_VISIBLE_DEVICES=4 \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 -e USE_FLAGGEMS=0 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$input:/variant:ro" -v "$bench:/bench:ro" -v "$column:/compiled-column:ro" -v "$resident:/compiled-resident:ro" -v "$half:/compiled-half:ro" -v "$output:/result" -v "$project/models/int8:/model:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/opt/flagos-flagtree:/variant:/bench${PYTHONPATH:+:$PYTHONPATH}" TRITON_CACHE_DIR=/result/triton-cache
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    python3 -u /variant/bench_down_pipeline_32k.py
' > "$output/worker.log" 2>&1
test -s "$output/report.json"
