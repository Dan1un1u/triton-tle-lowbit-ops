#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=cann-moe-decode-prefix-vllm
input="$root/$name-input"
result="$root/$name"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
for model in float int8; do
    test -s "$project/models/$model/config.json"
    test -s "$project/models/$model/model.safetensors.index.json"
done

probe="$root/cann-moe-runtime-route-probe"
confirm="$root/cann-gemm-finalize-metadata-confirm"
test "$(cat "$probe/exit-status")" = 0
test "$(cat "$root/cann-moe-fused-vllm-32k/exit-status")" = 0
printf "%s  %s\n" 2c5af9925114e03ddfc782b9dec5ad31ef01b541db5c67764c1a4243ad770079 "$root/cann-moe-fused-vllm-32k/report.json" | sha256sum --strict -c --status
test "$(cat "$confirm/exit-status")" = 0
sha256sum --strict --quiet -c <<PROOFS
3498ba546be0f0af15bca64767cffab5075c2ed41d953b862f7cb186fb1b4567  $probe/report.json
e83c5c5a67bfa40a897442c7cd6c66538d8c599fdc152cc7b6159b95f716b190  $confirm/report.json
PROOFS
python3 - "$probe/report.json" "$confirm/report.json" <<'CHECK_PROOFS'
import json, sys
from pathlib import Path
probe, confirm = [json.loads(Path(filename).read_text()) for filename in sys.argv[1:]]
assert probe["completed"] and confirm["completed"] and confirm["below_83_percent_full"]
for key in ("row_index_exact", "counts_exact", "codes_exact_vs_stock", "scales_exact_vs_stock"):
    assert probe["routing"]["custom_1"][key]
CHECK_PROOFS

mkdir "$result"
cleanup() {
    local status=$?
    if [[ -s "$result/container.cid" ]]; then
        docker stop --time 12 "$(cat "$result/container.cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >"$result/exit-status"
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
sha256sum "$input"/*.py "$input"/*.sh "$project"/models/{float,int8}/{config.json,model.safetensors.index.json} > "$result/inputs.sha256"

timeout --kill-after=20s 1600s docker run --rm --pull=never --network none --ipc=private --shm-size=8g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$result/container.cid" \
    --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e USE_FLAGGEMS=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/cache \
    -v "$input:/variant:ro" -v "$result:/result" -v "$project/models:/models:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/opt/flagos-flagtree:/variant${PYTHONPATH:+:$PYTHONPATH}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    export VLLM_HOST_IP=127.0.0.1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
    export VLLM_PLUGINS=ascend
    pkg=/vllm-workspace/vllm-ascend/vllm_ascend
    sha256sum "$pkg/device/device_op.py" "$pkg/ops/fused_moe"/{token_dispatcher,moe_comm_method,moe_mlp}.py > /result/vllm-ascend-source.sha256
    python3 -u /variant/probe_decode_prefix.py > /result/prefix-operator-check.log 2>&1
    for arm in counts prefix; do
        export FLAGOS_DECODE_PREFIX=0
        if [[ "$arm" == prefix ]]; then export FLAGOS_DECODE_PREFIX=1; fi
        export VLLM_CACHE_ROOT="/result/vllm-cache-$arm" TORCHINDUCTOR_CACHE_DIR="/result/inductor-$arm"
        python3 -u /variant/bench_decode_prefix.py "/result/$arm.json" --arm "$arm" > "/result/$arm.log" 2>&1
    done
    python3 -u /variant/bench_decode_prefix.py /result/report.json --merge /result/counts.json /result/prefix.json
' > "$result/worker.log" 2>&1
test -s "$result/report.json"
for arm in counts prefix; do
    grep -m 1 'Replaying aclgraph' "$result/$arm.log" >"$result/$arm-aclgraph.txt"
done
