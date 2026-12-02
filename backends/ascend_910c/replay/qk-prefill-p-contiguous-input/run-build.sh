#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
report=$(realpath -- "$1")
[[ "$report" == "$project/reports/quant-attention-resume-"* ]]
test -f "$project/.flagos-qwen3-int8"
input="$report/qk-prefill-p-contiguous-input"
result="$report/qk-prefill-p-contiguous"
mkdir "$result"
exec > "$result/worker.log" 2>&1

cleanup() {
    local status=$?
    if [[ -s "$result/container.cid" ]]; then
        docker stop --time 10 "$(cat "$result/container.cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >"$result/exit-status"
}
trap cleanup EXIT
exec 9>"$project/logs/ascend-baselines.lock"
flock -w 520 9
test "$(cat "$report/qk-prefill-k-scale-staged/exit-status")" = 0
test "$(cat "$report/qk-prefill-unitflag-v3/exit-status")" = 0
test "$(cat "$report/qk-prefill-unitflag-half-prob-v2/exit-status")" = 0
npu-smi info -t proc-mem -i 0 -c 0 | grep -F 'No process in device.'
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{index .Config.Labels "flagos.project"}}' "$image") == qwen3-int8-2507 ]]
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
mkdir "$result/cache"

mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
        -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi
timeout --kill-after=16s 620s docker run --rm --pull=never --network none --ipc=private --shm-size=4g \
    --name "flagos-$(basename "$report")-$(basename "$result")" --cidfile "$result/container.cid" \
    --label flagos.project=qwen3-int8-2507 \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/cache \
    "${mounts[@]}" -v "$input:/p-contiguous:ro" -v "$report/qk-prefill-qscale-hoist-input:/variant:ro" -v "$result:/result" \
    -v "$report/headwise-prefill-mass-guard-split-input/overlay:/candidate:ro" \
    -v "$report/headwise-prefill-mass-guard-split:/measured:ro" \
    -v "$report/qk-prefill-page-ready:/page-ready-bin:ro" -v "$report/qk-prefill-unitflag-half-prob-v2:/precision:ro" \
    -v "$report/qk-prefill-k-scale:/early:ro" -v "$report/qk-prefill-unitflag-v3:/unit:ro" -v "$report/qk-prefill-k-scale-staged:/staged:ro" -v "$report/qk-prefill-k-scale-staged-input:/check:ro" \
    -v "$report/qk-prefill-narrow-prefix-v2-input:/diag:ro" -v "$report/headwise-mass-guard-prefix-trace-input:/trace-carried:ro" \
    -v "$report/headwise-prefill-trace-v2-input:/trace-base:ro" -v "$report/headwise-pair-prefix-layout-input:/layout:ro" \
    -v "$report/headwise-pv-pairs-factored-input:/paired-proof:ro" -v "$report/headwise-pv-half-writeback-input:/timing:ro" \
    -v "$report/input:/baseline:ro" -v "$project/reports/attention-fp16-control-OjSidE:/control:ro" \
    -v "$project/reports/prefill-av-qdq-7ZZPtu/native:/fixture:ro" \
    -w /candidate --entrypoint /bin/bash "$image" /p-contiguous/compile-and-test.sh
