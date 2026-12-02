#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=tle-grouped-gemm-live-route-v2
input="$root/$name-input"
output="$root/$name"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
for checkpoint in int8 float; do
    test -s "$project/models/$checkpoint/model.safetensors.index.json"
done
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
attention="$root/qk-prefill-bf16-guard52-frozen-gate"
runtime="$root/qk-prefill-bf16-guard52-vllm"
test "$(cat "$attention/exit-status")" = 0
test "$(cat "$runtime/exit-status")" = 0
python3 - "$attention/entry/report.json" "$runtime/report.json" <<'CHECK_ATTENTION'
import json, sys
from pathlib import Path
attention, runtime = [json.loads(Path(path).read_bytes()) for path in sys.argv[1:]]
assert all(trial["completed"] for trial in attention["trials"].values())
for trial in attention["trials"].values():
    for key in ("ready", "update"):
        check = trial["checks"][key]
        assert check["same_graph_restored"]
        assert all(case["relative_l2"]["all_valid"] < 0.01 for case in check["cases"].values())
fp16 = attention["trials"]["torch.float16"]
assert max(fp16["pool_distance_to_gate_ms"]["all_valid"].values()) <= 0
assert runtime["completed"] and runtime["graph"] == "FULL_DECODE_ONLY" and runtime["input_tokens"] == 32768
expected = attention["guard52_bf16_sha256"]
for result in runtime["samples"]["guard52"]:
    assert len(result["attention_workers"]) == 2
    for worker in result["attention_workers"]:
        assert worker["binary_sha256"] == expected and worker["launches"] == 48
CHECK_ATTENTION
npu-smi info -t proc-mem -i 0 -c 0 | grep -F 'No process in device.'
mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

timeout --kill-after=15s 700s docker run --rm --pull=never --network none --ipc=private --shm-size=4g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$input:/variant:ro" -v "$output:/result" -v "$project/models:/models:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/opt/flagos-flagtree:/variant${PYTHONPATH:+:$PYTHONPATH}"
    export TRITON_CACHE_DIR=/result/triton-cache
    python3 -u /variant/bench_tle_live_route.py --int8-checkpoint /models/int8 --float-checkpoint /models/float --output /result/report.json
' > "$output/worker.log" 2>&1
test -s "$output/report.json"
