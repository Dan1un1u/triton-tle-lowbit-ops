#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=tle-grouped-gemm-mte3-wide-full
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
runtime="$root/qk-prefill-physical-v-vllm"
base_input="$root/tle-grouped-gemm-live-route-v2-input"
prior="$root/tle-grouped-gemm-live-route-v2"
build="$root/tle-grouped-gemm-mte3-wide-build"
smoke="$root/tle-grouped-gemm-mte3-atomic-addresses-smoke"
test "$(cat "$build/exit-status")" = 0
test "$(cat "$smoke/exit-status")" = 0
(cd "$build" && sha256sum --strict --quiet -c result-sha256.txt)
python3 - "$smoke/report.json" <<'CHECK_ATOMICS'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["completed"] and "direct" in r["passed_arms"]
assert len(r["checks"]) == 5
assert all(case["direct"]["guard_rows"] and case["direct"]["relative_l2"] < 2e-6
           for case in r["checks"].values())
CHECK_ATOMICS
test "$(cat "$prior/exit-status")" = 0
stripe="$root/tle-grouped-gemm-column-stripes"
test "$(cat "$stripe/exit-status")" = 0
printf '%s  %s\n' 75e6b66a673354dbc970388eebe24a52b41ef7abae47ef5338ddc13adce94f92 "$stripe/report.json" | sha256sum -c --status
printf '%s  %s\n' e237aa9a091d8d4f897a0cceb734900cfaaebf64c7984e55169630420f1a3351 "$prior/report.json" | sha256sum -c --status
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
expected = "64e007f7f6eee51cc9726e2909c75cde75ba500634dd7e6f99b2ca528587bbd4"
assert all(runtime["same_generated_ids_by_round"]["physical_v"])
for result in runtime["samples"]["physical_v"]:
    assert len(result["attention_workers"]) == 2
    for worker in result["attention_workers"]:
        assert worker["binary_sha256"] == expected and worker["launches"] == 48
CHECK_ATTENTION
npu-smi info -t proc-mem -i 0 -c 0 | grep -F 'No process in device.'
mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

timeout --kill-after=15s 850s docker run --rm --pull=never --network none --ipc=private --shm-size=4g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$input:/variant:ro" -v "$build:/compiled:ro" -v "$base_input:/base-input:ro" -v "$output:/result" -v "$project/models:/models:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/opt/flagos-flagtree:/variant:/base-input${PYTHONPATH:+:$PYTHONPATH}"
    export TRITON_CACHE_DIR=/result/triton-cache
    python3 -u /variant/smoke_dma.py
    python3 -u /variant/bench_tle_live_route.py --int8-checkpoint /models/int8 --float-checkpoint /models/float --output /result/report.json
' > "$output/worker.log" 2>&1
test -s "$output/report.json"
