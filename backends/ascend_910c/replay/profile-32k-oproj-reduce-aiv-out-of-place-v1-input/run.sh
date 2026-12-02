#!/usr/bin/env bash
set -euo pipefail
project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
input=$(realpath -- "$(dirname -- "$0")")
name=$(basename -- "$input")
name="${name%-input}"
[[ "$name" == profile-32k-oproj-reduce-* && "$input" == "$root/$name-input" ]]
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
out="$root/$name"
mkdir "$out"
cleanup() {
    local rc=$?
    if [[ -s "$out/container.cid" ]]; then
        docker stop --time 10 "$(<"$out/container.cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$rc" > "$out/exit-status"
}
trap cleanup EXIT
exec 9>"$project/logs/ascend-baselines.lock"
flock -w 1200 9
for device in 0 1; do
    npu-smi info -t proc-mem -i 1 -c "$device" | grep -F 'No process in device.'
done
bench="$root/tle-grouped-gemm-live-route-v2-input"
test -s "$bench/bench_gemm_profile.py"
timeout --kill-after=15s 380s docker run --rm --runtime=ascend --pull=never --network none --ipc=private --shm-size=4g \
    --name "flagos-$(basename "$root")-$name" --label flagos.project=qwen3-int8-2507 --cidfile "$out/container.cid" \
    -e ASCEND_VISIBLE_DEVICES=2,3 -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e OMP_NUM_THREADS=1 -e TASK_QUEUE_ENABLE=0 -e USE_FLAGGEMS=0 \
    -e HF_HUB_OFFLINE=1 -e NO_PROXY=127.0.0.1,localhost -e no_proxy=127.0.0.1,localhost \
    -v "$bench:/bench:ro" -v "$project/models/int8:/model:ro" -v "$input:/variant:ro" \
    -v "$out:/result" --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/bench${PYTHONPATH:+:$PYTHONPATH}"
    sdk=/usr/local/Ascend/cann-9.0.0/aarch64-linux
    g++ -std=c++17 -O2 -fPIC -shared -I"$sdk/include" /variant/hccl_aiv_out_of_place.cc \
        -L"$sdk/lib64" -Wl,--no-as-needed -l:libhccl.so -o /result/hccl_aiv_out_of_place.so
    python3 -u /variant/bench_oproj_aiv_group.py /result/default/report.json --checkpoint /model
' >"$out/worker.log" 2>&1
test -s "$out/default/report.json"
