#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=qk-prefill-narrow-full-v3
input="$root/$name-input"
output="$root/$name"
lowering="$root/qk-prefill-fixpipe-lowering-v3"
wide="$root/headwise-prefill-mass-guard-split"
test "$(cat "$wide/entry-exit-status")" = 0
test "$(cat "$lowering/narrow_linked.exit")" = 0
printf '%s  %s\n' f02ca442a922877394656b029b701ed802aa58b22909a6f3d1c1d67888b69903 "$lowering/narrow_linked.o" | sha256sum -c --status
(cd "$wide-input/overlay/quant_attention" && sha256sum -c --status "$wide/source-sha256.txt")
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
npu-smi info -t proc-mem -i 0 -c 0 | grep -F "No process in device."
mkdir "$output/cache"
cp -a "$wide/triton-cache/." "$output/cache/"
mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi
timeout --kill-after=20s 900s docker run --rm --pull=never --network none --ipc=private --shm-size=8g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/cache \
    -v "$input:/variant:ro" -v "$output:/result" -v "$lowering:/lowering:ro" -v "$wide-input:/wide-input:ro" \
    -v "$root/input:/baseline:ro" -v "$root/headwise-pair-prefix-layout-input:/layout:ro" \
    -v "$root/headwise-pv-half-writeback-input:/timing:ro" -v "$root/headwise-pv-pairs-factored-input:/paired-proof:ro" \
    -v "$project/reports/attention-fp16-control-OjSidE:/control:ro" \
    -v "$project/reports/prefill-av-qdq-7ZZPtu/native:/fixture:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/wide-input/overlay:/opt/flagos-flagtree:/variant:/wide-input:/layout:/timing:/paired-proof:/baseline:/control${PYTHONPATH:+:$PYTHONPATH}"
    python3 -u /variant/verify_full.py --out /result/entry --binary /lowering/narrow_linked.o
' > "$output/worker.log" 2>&1
