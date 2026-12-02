#!/usr/bin/env bash
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=profile-32k-swiglu-quant-native-vector-v1
input="$root/$name-input"
output="$root/$name"
attribution="$root/tle-e2e-decode-attribution"
bench="$root/tle-grouped-gemm-live-route-v2-input"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
test "$(cat "$attribution/exit-status")" = 0
test -s "$attribution/report.json"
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
timeout --kill-after=15s 920s docker run --rm --runtime=ascend --pull=never --network none --ipc=private --shm-size=4g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    -e ASCEND_VISIBLE_DEVICES=4 \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 -e USE_FLAGGEMS=0 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$input:/variant:ro" -v "$bench:/bench:ro" -v "$output:/result" -v "$project/models/int8:/model:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/opt/flagos-flagtree:/variant:/bench${PYTHONPATH:+:$PYTHONPATH}" TRITON_CACHE_DIR=/result/triton-cache
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        -c /variant/swiglu_quant_native_vec.cce -o /result/swiglu-quant.o
    sha256sum /result/swiglu-quant.o
    python3 -u /variant/bench_swiglu_quant_native_vec.py /result/report.json --checkpoint /model --cases /variant/cases.json
' > "$output/worker.log" 2>&1
test -s "$output/report.json"
