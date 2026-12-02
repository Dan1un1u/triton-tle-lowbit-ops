#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=qk-prefill-sparse-rejected-pack
input="$root/$name-input"
output="$root/$name"
wide="$root/headwise-prefill-mass-guard-split"
test "$(cat "$root/qk-prefill-joined-tail-update-profile/exit-status")" = 0
(cd "$wide-input/overlay/quant_attention" && sha256sum -c --status "$wide/source-sha256.txt")
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{index .Config.Labels "flagos.project"}}' "$image") == qwen3-int8-2507 ]]
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
basis="$root/qk-prefill-page-kv-write-input"
compact="$root/qk-prefill-compact-fallback-full"
test "$(cat "$compact/exit-status")" = 0
printf '%s  %s\n' 33dc573f79bf277c1cbd6e0e708d10ddc69c0416905dbe3176a9586ca9742371 "$compact/entry/report.json" | sha256sum -c --status
prepare="$root/qk-prefill-kv-prepare"
test "$(cat "$prepare/exit-status")" = 0
test "$(cat "$root/qk-prefill-page-kv-write/exit-status")" = 0
sha256sum --strict --quiet -c <<CHECK_WRITES
c7de9ced7d695cf7c317245c0a93802a60b68c63dad58865d18e3047fee0ebe8  $basis/kv_tile.py
b108d36d83052c55a588eef8b8a1aec93cf49317c4637509c8da6e7f988e1bea  $basis/verify_kv_write.py
CHECK_WRITES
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
flock -w 900 9
npu-smi info -t proc-mem -i 0 -c 0 | grep -F 'No process in device.'
mkdir "$output/cache"
cp -a "$wide/triton-cache/." "$output/cache/"
mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

timeout --kill-after=20s 720s docker run --rm --pull=never --network none --ipc=private --shm-size=8g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/cache \
    -v "$input:/variant:ro" -v "$basis:/write-basis:ro" -v "$output:/result" -v "$wide-input:/wide-input:ro" -v "$root/input:/baseline:ro" \
    -v "$compact:/compact-ref:ro" -v "$prepare-input:/prepare:ro" \
    -v "$root/headwise-pair-prefix-layout-input:/layout:ro" -v "$root/headwise-pv-half-writeback-input:/timing:ro" \
    -v "$root/headwise-pv-pairs-factored-input:/paired-proof:ro" \
    -v "$project/reports/attention-fp16-control-OjSidE:/control:ro" \
    -v "$project/reports/prefill-av-qdq-7ZZPtu/native:/fixture:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/wide-input/overlay:/opt/flagos-flagtree:/variant:/compact-ref:/prepare:/write-basis:/wide-input:/layout:/timing:/paired-proof:/baseline:/control${PYTHONPATH:+:$PYTHONPATH}"
    timeout --kill-after=15s 450s python3 -u /variant/verify_pack_enabled.py --output /result/entry
' >"$output/worker.log" 2>&1
