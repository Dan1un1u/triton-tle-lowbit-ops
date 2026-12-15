#!/usr/bin/env bash
set -euo pipefail

mode=${1:-}
run_id=${2:-}
if [[ ! "$mode" =~ ^(verify|attention|pair|profile-prefill|profile-decode)$ || ! "$run_id" =~ ^[a-z0-9][a-z0-9-]*$ ]]; then
    echo "Usage: bash $0 {verify|attention|pair|profile-prefill|profile-decode} RUN_ID" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(realpath -- "$here/../../..")
baseline="$here/../baselines/qwen3-30b-20261204"
export FLAGOS_T150_ROOT=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
export FLAGOS_T150_DEVICES=${FLAGOS_T150_DEVICES:-0,1}
if [[ "$mode" != verify && "$mode" != attention && ! "$FLAGOS_T150_DEVICES" =~ ^[0-9]+,[0-9]+$ ]]; then
    echo "Choose two idle logical dies on one physical board for TP=2." >&2
    exit 2
fi
IFS=, read -r first second <<< "$FLAGOS_T150_DEVICES"
if [[ "$first" = "$second" ]]; then
    echo "TP=2 needs two distinct logical device IDs." >&2
    exit 2
fi

runtime=${FLAGOS_T150_RUNTIME:-$FLAGOS_T150_ROOT/baselines/qwen3-30b-tiangai150-20261204}
export FLAGOS_T150_OVERLAY="$runtime/overlay/site"
export FLAGOS_T150_BENCH_DATA="$baseline"
python3 "$here/verify-runtime.py" "$baseline" "$runtime" "$FLAGOS_T150_ROOT"
if [[ "$mode" = verify ]]; then
    (cd "$runtime/overlay" && sha256sum --quiet -c "$runtime/overlay.sha256")
fi

mkdir -p "$FLAGOS_T150_ROOT/reports"
out="$FLAGOS_T150_ROOT/reports/$run_id"
mkdir "$out"
profile_src="$out/profile-sources"
if [[ "$mode" != verify && "$mode" != attention ]]; then
    mkdir "$profile_src"
    if [[ "$mode" = profile-decode ]]; then
        tar -xzf "$baseline/profiling-sources.tar.gz" -C "$profile_src" decode-markers
    else
        tar -xzf "$baseline/profiling-sources.tar.gz" -C "$profile_src" bf16-prefill
    fi
fi

run() {
    local arm=$1 source=$2 entry=$3 tag job status
    shift 3
    tag="$run_id-$arm"
    job="flagos-t150-$tag"
    [[ ! -e "$FLAGOS_T150_ROOT/reports/$tag" ]]
    printf 'START %s\n' "$tag"
    bash "$repo/qwen3_int8/run_t150_portable.sh" "$source" "$tag" "$entry" "$@"
    if ! status=$(timeout 1000s docker wait "$job"); then
        docker logs "$job" > "$out/$arm.log" 2>&1 || true
        docker stop --time 15 "$job" >/dev/null 2>&1 || true
        return 1
    fi
    docker logs "$job" > "$out/$arm.log" 2>&1
    printf 'END %s %s\n' "$tag" "$status"
    [[ "$status" = 0 ]]
}

unset USE_FLAGGEMS VLLM_FL_FLAGOS_BLACKLIST FLAGOS_PREFILL_SOFTMAX_TRIAL FLAGOS_PREFILL_GUARD_STRESS FLAGOS_T150_PREFILL_I8PV
unset FLAGOS_T150_SPECIALIZED_PREFILL FLAGOS_T150_SPECIALIZED_DECODE FLAGOS_T150_SPECIALIZED_MOE FLAGOS_T150_TRANSPOSED_V
unset FLAGOS_T150_FLOAT_MOE FLAGOS_T150_ATTENTION FLAGOS_PREFILL_RECORD_GUARD FLAGOS_T150_NATIVE_DECODE_PROFILE
if [[ "$mode" = verify ]]; then
    run verify "$repo" verify
    printf 'Validation %s/reports/%s-verify/validation.json\n' "$FLAGOS_T150_ROOT" "$run_id"
    exit
fi

if [[ "$mode" = attention ]]; then
    export USE_FLAGGEMS=0 FLAGOS_PREFILL_RECORD_GUARD=1 FLAGOS_PREFILL_SOFTMAX_TRIAL=checkedbf
    args=(
        --device cuda:0 --operator attention --bits 8 --heads 16 --kv-heads 2 --queries 8192 --keys 32768
        --paged --native-paged-flash --t150-prefill --t150-dequantize-value --t150-stage-kv
        --t150-grouped-kv-write --t150-query-load grouped --include-kv-update --page-size 128
        --block-queries 512 --block-keys 128 --keys-per-split 32768 --fp16-pv --full-reference
        --warmup 5 --repeats 17 --graph --output /reports/attention.json
    )
    run ordinary "$repo" attention "${args[@]}"
    FLAGOS_PREFILL_GUARD_STRESS=1 run stress "$repo" attention "${args[@]}"
    python3 - "$FLAGOS_T150_ROOT/reports" "$run_id" "$repo" <<'PYCASE'
import json
from pathlib import Path
import sys

root, tag = Path(sys.argv[1]), sys.argv[2]
for case, reruns in (("ordinary", 0), ("stress", 256)):
    path = root / f"{tag}-{case}" / "attention.json"
    result = json.loads(path.read_bytes())
    import hashlib
    source = Path(sys.argv[3]) / "qwen3_int8/t150_prefill_attention.py"
    if result.get("prefill_source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest():
        raise SystemExit("Attention source mismatch in " + str(path))
    check = result["checked_outputs"]
    guard = result["kernel_resources"]["tile_domain_check"]
    assert result["timing"] == "device_graph" and check["low_bit_full_relative_l2"] < 0.01
    assert all(check["graph_replay_matches_verified_output"].values())
    assert guard["tiles"] == 256 and guard["rerun_tiles"] == reruns
    print(case, result["median_ms"], "relative L2", check["low_bit_full_relative_l2"], guard)
PYCASE
    printf 'Attention %s/reports/%s-{ordinary,stress}/attention.json\n' "$FLAGOS_T150_ROOT" "$run_id"
    exit
fi

args=(--warmup 1 --repeats 2)
bf16_source="$profile_src/bf16-prefill"
custom_source="$repo"
if [[ "$mode" = profile-prefill ]]; then
    args+=(--prefill-trace-after /reports/prefill.json)
elif [[ "$mode" = profile-decode ]]; then
    args=(--warmup 1 --repeats 1)
    export FLAGOS_T150_NATIVE_DECODE_PROFILE=1
    bf16_source="$profile_src/decode-markers"
    custom_source="$bf16_source"
fi

(
    export FLAGOS_PROFILE_PORTABLE=0 FLAGOS_PROFILE_QUANT=0 FLAGOS_T150_FLOAT_MOE=1 FLAGOS_T150_ATTENTION=prefill-decode
    run bf16 "$bf16_source" float-profile "${args[@]}"
)
(
    export USE_FLAGGEMS=0 FLAGOS_PROFILE_PORTABLE=1 FLAGOS_PROFILE_QUANT=1 FLAGOS_PREFILL_RECORD_GUARD=1
    export FLAGOS_T150_PREFILL_TILE=256x128 FLAGOS_T150_SPECIALIZED_PREFILL=1 FLAGOS_T150_SPECIALIZED_DECODE=1
    export FLAGOS_T150_SPECIALIZED_MOE=1 FLAGOS_T150_TRANSPOSED_V=1
    run w8a8 "$custom_source" bench "${args[@]}"
)

python3 "$here/verify-results.py" "$FLAGOS_T150_ROOT/reports" "$run_id" "$mode"
