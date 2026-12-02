#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
report=$(realpath -- "$1")
[[ "$report" == "$project/reports/quant-attention-resume-"* ]]
test -f "$project/.flagos-qwen3-int8"
name=headwise-prefill-mass-guard-split
input="$report/$name-input"
result="$report/${2:-$name}"
[[ $(basename "$result") =~ ^headwise-prefill-mass-guard(-[a-z0-9-]+)?$ ]]
[[ $(dirname "$result") == "$report" ]]
previous="$report/headwise-pair-natural-entry"
layout="$report/headwise-pair-prefix-layout"
scales="$report/headwise-prefill-vllm-v2/value-head-scales.json"
wheel="$project/reports/quant-attention-20261128-045520-wlan/triton_w4a8_migration-0.1.0-py3-none-any.whl"
test -s "$wheel"
test -s "$scales"
test "$(cat "$previous/exit-status")" = 0
test "$(cat "$report/headwise-prefix-carried-vllm-retry/exit-status")" = 0
mkdir "$result"
cleanup() {
    local status=$?
    for cid in "$result/entry.cid" "$result/pair_fp16_w8a8/container.cid" "$result/carry_bf16_w8a8/container.cid"; do
        if [[ -s "$cid" ]]; then docker stop --time 20 "$(cat "$cid")" >/dev/null 2>&1 || true; fi
    done
    printf '%s\n' "$status" >"$result/exit-status"
}
trap cleanup EXIT

exec 9>"$project/logs/ascend-baselines.lock"
flock -w 1500 9
npu-smi info -t proc-mem -i 0 -c 0 | grep -F 'No process in device.'
printf '%s  %s\n' 7fcfab59cc2449a5b0a452a0797150553cc8582c46fe9d02c03343576be31916 "$scales" | sha256sum -c --status
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{index .Config.Labels "flagos.project"}}' "$image") == qwen3-int8-2507 ]]
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]

mkdir "$result/triton-cache"
cp -a "$report/headwise-prefix-carried-vllm-retry/triton-cache/." "$result/triton-cache/"
(cd "$input/overlay/quant_attention" && sha256sum *.py) > "$result/source-sha256.txt"
common=(--rm --pull=never --network none --ipc=private --shm-size=8g
        --label flagos.project=qwen3-int8-2507
        --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
        -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro"
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1
        -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/triton-cache
        -v "$input:/variant:ro" -v "$result:/result" -w /result --entrypoint /bin/bash)
if [[ -f /etc/ascend_install.info ]]; then
    common+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi
label="flagos-$(basename "$report")-$(basename "$result")"
code=0
timeout --kill-after=25s 1200s docker run "${common[@]}" --name "$label-entry" --cidfile "$result/entry.cid" \
    -e ASCEND_RT_VISIBLE_DEVICES=0 \
    -v "$previous-input/overlay:/previous:ro" -v "$layout-input:/layout:ro" \
    -v "$report/input:/baseline:ro" -v "$report/headwise-pv-half-writeback-input:/timing:ro" \
    -v "$report/headwise-pv-pairs-factored-input:/paired-proof:ro" \
    -v "$project/reports/attention-fp16-control-OjSidE:/control:ro" \
    -v "$project/reports/prefill-av-qdq-7ZZPtu/native:/fixture:ro" "$image" -c '
    set -eo pipefail
    for script in /usr/local/Ascend/cann-9.0.0/set_env.sh /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [[ -f "$script" ]]; then source "$script"; break; fi
    done
    export PYTHONPATH="/variant/overlay:/opt/flagos-flagtree:/variant:/layout:/timing:/paired-proof:/baseline:/control${PYTHONPATH:+:$PYTHONPATH}"
    python3 -u /variant/verify_score_guard.py --out /result/entry
' >"$result/entry.log" 2>&1 || code=$?
printf '%s\n' "$code" >"$result/entry-exit-status"
printf 'FLAGOS_MASS_ENTRY_EXIT %s\n' "$code"
if [[ "$code" != 0 ]]; then exit "$code"; fi

status=0
for arm in carry_bf16_w8a8; do
    for chip in 0 1; do
        npu-smi info -t proc-mem -i 0 -c "$chip" | grep -F 'No process in device.'
    done
    mkdir "$result/$arm"
    printf 'FLAGOS_MASS_RUNTIME_ARM %s\n' "$arm"
    code=0
    timeout --kill-after=25s 1300s docker run "${common[@]}" \
        --name "$label-$arm" --cidfile "$result/$arm/container.cid" \
        --device /dev/davinci1 -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e USE_FLAGGEMS=0 \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
        -e VLLM_HOST_IP=127.0.0.1 -e NO_PROXY=127.0.0.1,localhost -e no_proxy=127.0.0.1,localhost \
        -v "$scales:/value-head-scales.json:ro" -v "$project/models:/models:ro" \
        -v "$wheel:/bundle/$(basename "$wheel"):ro" "$image" -c '
        set -eo pipefail
        for script in /usr/local/Ascend/cann-9.0.0/set_env.sh /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
            if [[ -f "$script" ]]; then source "$script"; break; fi
        done
        python3 -m pip --disable-pip-version-check install --no-index --no-deps --target /tmp/headwise-entry /bundle/*.whl
        export PYTHONPATH="/variant/overlay:/opt/flagos-flagtree:/variant:/tmp/headwise-entry${PYTHONPATH:+:$PYTHONPATH}"
        export VLLM_PLUGINS=ascend,flagos_tle_attention FLAGOS_TLE_ATTENTION_BITS=8
        export FLAGOS_TLE_ATTENTION_VALUE_SCALES=/value-head-scales.json FLAGOS_TLE_ATTENTION_PREFILL=direct
        export FLAGOS_TLE_ATTENTION_DECODE=split512 FLAGOS_TLE_ATTENTION_LOG2=0 FLAGOS_TLE_ATTENTION_ACLGRAPH=1
        arm="$1"
        export FLAGOS_TLE_ATTENTION_PREFILL_PV=fp16_pair
        if [[ "$arm" == carry_bf16_w8a8 ]]; then
            export FLAGOS_TLE_ATTENTION_PREFILL_PV=bf16_carry
            export FLAGOS_BENCH_GUARD_MARKER="/result/$arm/probe-warmup" FLAGOS_BENCH_GUARD_LAYERS=48
            export PYTHONPATH="/variant/probe:$PYTHONPATH"
        fi
        python3 -u /variant/bench_packed_vllm.py "$arm" "/result/$arm/metrics.json"
    ' score-guard "$arm" >"$result/$arm/worker.log" 2>&1 || code=$?
    log="$result/$arm/worker.log"
    if [[ "$code" == 0 ]]; then
        pv=fp16
        carry=0
        if [[ "$arm" == carry_bf16_w8a8 ]]; then pv=bf16_carry; carry=1; fi
        for rank in 0 1; do
            for keys in 8192 16384 24576 32768; do
                expected="FLAGOS_TLE_FIXED_P_PREFILL queries=8192 kv_bound=$keys pv=$pv log2=0 running_max=1 paired_pv=1 carry_pv=$carry"
                grep -F "Worker_TP$rank" "$log" | grep -F "$expected" || code=3
                if [[ "$carry" == 1 ]]; then
                    grep -F "FLAGOS_MASS_GUARD_WARM rank=$rank kv=$keys layers=48 accepted_tiles=" "$log" || code=4
                fi
            done
            grep -F "Worker_TP$rank" "$log" | grep -F "FLAGOS_TLE_ATTENTION phase=decode" | grep -F "mode=split512 graph_capture=1" || code=3
        done
        grep -F "Replaying aclgraph" "$log" || code=3
    fi
    printf '%s\n' "$code" >"$result/$arm/exit-status"
    printf 'FLAGOS_MASS_RUNTIME_EXIT %s %s\n' "$arm" "$code"
    if [[ "$code" != 0 ]]; then status=1; fi
done
exit "$status"
