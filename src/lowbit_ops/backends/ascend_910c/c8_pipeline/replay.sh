#!/usr/bin/env bash
set -euo pipefail
umask 077

bundle=$(cd -- "$(dirname -- "$0")" && pwd -P)
project=/data/flagos-qwen3-int8-2507
frozen="$project/reports/quant-attention-resume-migration-bpGYpi"
image=local/flagos-qwen3-int8:ascend-flagtree-2507
name=c8-decode-host-compat-v2
usage() {
    printf 'Usage: %s operator <idle logical die> | e2e\n' "$0" >&2
    exit 2
}

[[ $# -gt 0 ]] || usage
case "$1" in
    operator) [[ $# == 2 && "$2" =~ ^[0-9]+$ ]] || usage ;;
    e2e) [[ $# == 1 ]] || usage ;;
    *) usage ;;
esac
test -f "$project/.flagos-qwen3-int8"
test "$(docker image inspect --format '{{.Id}}' "$image")" = \
    sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
(cd "$bundle" && sha256sum --strict --quiet -c SHA256SUMS)

run_operator() {
    local die=$1 map board chip run fixture
    fixture="$frozen/c8-gate-pipeline-capture-v1"
    cmp "$bundle/evidence/capture-index.json" "$fixture/report.json"
    exec 9>"$project/logs/ascend-baselines.lock"
    flock -n 9
    map=$(npu-smi info -m | awk -v die="$die" '$1 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && $3 == die {print $1, $2; exit}')
    [[ -n "$map" ]] || { printf 'No device for logical die %s\n' "$die" >&2; exit 1; }
    read -r board chip <<< "$map"
    npu-smi info -t proc-mem -i "$board" -c "$chip" | grep -F 'No process in device.'
    awk -v die="$die" '
        /^ns_id / {exclusive=($2<128)}
        /^[ \t]+[0-9]+[ \t]+[0-9]+/ && exclusive && $2 == die {busy=1}
        END {exit busy}
    ' /proc/uda/namespace_node

    run=$(mktemp -d "$project/reports/c8-fixpipe-pipeline-XXXXXX")
    printf 'Operator replay: %s\n' "$run"
    mkdir "$run/cache"
    cp -- "$bundle/bench.py" "$bundle"/kernels/*.o "$bundle/evidence/serial-reference.json" "$run/"
    timeout --kill-after=15s 480s docker run --runtime=ascend --rm --pull=never --network none \
        --ipc=private --shm-size=4g --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$run")" \
        --cidfile "$run/container.cid" -e ASCEND_VISIBLE_DEVICES="$die" -e ASCEND_RT_VISIBLE_DEVICES=0 \
        -e USE_FLAGGEMS=0 -e TASK_QUEUE_ENABLE=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/cache \
        -v "$run:/result" -v "$fixture:/capture:ro" -v "$project/models/int8:/model:ro" \
        -v "$frozen/profile-32k-gate-up-complete-ab-v1-input:/baseline:ro" \
        -v "$frozen/tle-grouped-gemm-live-route-v2-input:/bench:ro" \
        -v "$bundle/overlay/swiglu_quant_native_runtime.py:/result/swiglu_quant_native_runtime.py:ro" \
        -v "$bundle/kernels:/candidate:ro" --entrypoint /bin/bash "$image" -c '
            set -eo pipefail
            source /usr/local/Ascend/cann-9.0.0/set_env.sh
            export PYTHONPATH="/result:/opt/flagos-flagtree:/baseline:/bench${PYTHONPATH:+:$PYTHONPATH}"
            export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
            FLAGOS_KEEP_PREACT_HALF=0 python3 -u /result/bench.py
        ' 2>&1 | tee "$run/worker.log"
}

run_e2e() {
    local run item result
    test -d "$frozen/$name/trajectory"
    run=$(mktemp -d "$project/reports/quant-attention-resume-c8-pipeline-XXXXXX")
    printf 'End-to-end replay: %s\n' "$run"
    for item in "$frozen"/*; do
        case "$(basename "$item")" in "$name"|*.log|*.status|*.pid) continue ;; esac
        ln -s -- "$item" "$run/$(basename "$item")"
    done
    mkdir -p "$run/$name/w8a8" "$run/prefill-fixpipe" "$run/swiglu-prefill-tile32"
    ln -s -- "$frozen/$name/trajectory" "$run/$name/trajectory"
    cp -- "$bundle/kernels/tile32-tree.o" "$run/swiglu-prefill-tile32/"
    cp -- "$bundle/kernels/c8_fast_fixpipe.o" "$bundle/kernels/swiglu_row_scale.o" \
        "$bundle/kernels/c8_fixpipe_band.o" "$bundle/kernels/swiglu_band.o" "$run/prefill-fixpipe/"
    python3 "$bundle/prepare_overlay.py" "$run/$name/w8a8-input"
    bash "$run/$name/w8a8-input/run.sh" "$run"
    result="$run/$name/w8a8/paired/c8-result.json"
    python3 "$bundle/summarize.py" "$result"
}

case "$1" in
    operator) run_operator "$2" ;;
    e2e) run_e2e ;;
esac
