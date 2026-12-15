#!/usr/bin/env bash
set -euo pipefail

backend=$(cd "$(dirname "$0")/.." && pwd)
repo=$(cd "$backend/../.." && pwd)
baseline="$backend/baselines/qwen3-30b-20261209"
resources=${BW1000_RESOURCES:-/data/flagos-qwen3-bw1000/baselines/qwen3-30b-bw1000-20261209}
models=${BW1000_MODELS:-/public-flash/flagos-qwen3-bw1000/models}
image=harbor.sourcefind.cn:5443/hcu/admin/base/custom@sha256:688d7f3941ad4438d3f147c2abeeea606104b0a3bae6feea4e9e82e17b5e5363
aiter_csv=/usr/local/lib/python3.10/dist-packages/aiter/configs/tuned_fmoe_asm_shuffle.csv
python=${PYTHON:-python3}

fail() { printf '%s\n' "$*" >&2; exit 2; }
usage() {
    printf '%s\n' \
        "bash $0 verify" \
        "bash $0 compare [run-directory]" \
        "bash $0 {pair|operators|profile|capture-rms} new-run-directory /dev/dri/renderD135 [operator ...]"
}

action=${1:-}
if [[ "$action" == verify ]]; then
    (cd "$repo" && sha256sum --quiet --check "$baseline/source.sha256")
    (cd "$resources" && sha256sum --quiet --check "$baseline/external/compiler.sha256")
    (cd "$resources" && sha256sum --quiet --check "$baseline/external/fixtures.sha256")
    (cd "$models" && sha256sum --quiet --check "$baseline/external/models.sha256")
    docker image inspect "$image" --format '{{.Id}}'
    printf '%s\n' 'BW1000 frozen source, compiler, inputs and model metadata verified'
    exit
fi
if [[ "$action" == compare ]]; then
    exec "$python" "$backend/tools/compare.py" "$baseline/evidence" "${@:2}"
fi
case "$action" in
    pair|operators|profile|capture-rms) ;;
    -h|--help|'') usage; exit ;;
    *) usage; fail "Unknown action: $action" ;;
esac

[[ "$#" -ge 3 ]] || { usage; exit 2; }
out=$2
render=$3
shift 3
build=${BW1000_ATTENTION_BUILD:-0}
tested=${BW1000_ATTENTION_FROM:-}
loader=(--reload)
if [[ "$build" == 1 ]]; then
    [[ "$action" == operators && "$*" == attention && -z "$tested" ]] || fail "Build with operators OUT RENDER attention"
    loader=()
elif [[ "$build" != 0 ]]; then
    fail "BW1000_ATTENTION_BUILD must be 0 or 1"
elif [[ -n "$tested" ]]; then
    [[ "$action" == pair || "$action" == profile ]] || fail "Use BW1000_ATTENTION_FROM with pair/profile"
elif [[ "$action" != capture-rms ]]; then
    hip="$baseline/runtime/attention_wave_fragment_pairs.hip"
    [[ $(sha256sum "$hip" | cut -d' ' -f1) == c065ebd9bb9a82af9b952c12ed4b786e74bc07cd6efa08c7400858a62e4fc0d9 ]] ||
        fail "Edited HIP source. Use BW1000_ATTENTION_BUILD=1 then BW1000_ATTENTION_FROM."
fi
[[ "$render" =~ ^/dev/dri/renderD[0-9]+$ && -c "$render" ]] || fail "Choose a BW1000 render node"
render_name=${render##*/}
device=$(readlink -f "/sys/class/drm/$render_name/device")
pci=${device##*/}
[[ "$pci" =~ ^[[:xdigit:]]{4}:([[:xdigit:]]{2}):[[:xdigit:]]{2}\.[0-7]$ ]] || fail "Cannot read PCI address for $render"
pci_bus=$((16#${BASH_REMATCH[1]}))
cards=("$device"/drm/card[0-9]*)
[[ "${#cards[@]}" -eq 1 ]] || fail "Expected one paired DRM card for $render"
card="/dev/dri/${cards[0]##*/}"
[[ -c "$card" && -c /dev/kfd ]] || fail "Missing $card or /dev/kfd"
lock_dir=${BW1000_LOCK_DIR:-$(dirname "$(dirname "$resources")")}
[[ -d "$lock_dir" ]] || fail "Card lock directory missing: $lock_dir"
lock_index=$(( ${render_name#renderD} - 128 ))
exec 9>"$lock_dir/card$lock_index.lock"
flock -n 9 || fail "Another BW1000 replay holds the lock for $render"

wait_idle() {
    local attempts=0
    while fuser -s "$render" "$card" || [[ $(< "$device/gpu_busy_percent") -ne 0 ||
              $(< "$device/mem_info_vram_used") -ge 67108864 ]]; do
        if ((attempts >= 15)); then
            fail "$render/$card is busy. Choose an idle card."
        fi
        attempts=$((attempts + 1))
        sleep 2
    done
}

for path in "$resources/compiler/triton" "$resources/fixtures" "$models"; do
    [[ -d "$path" ]] || fail "Required path missing: $path"
done
docker image inspect "$image" --format '{{.Id}}' >/dev/null
wait_idle
mkdir -p "$(dirname "$out")"
mkdir "$out" || fail "Use a new run directory: $out"
out=$(cd "$out" && pwd)
cp -R "$baseline/runtime/." "$out/"
ln -s /fixtures/pipeline-swiglu-layer47.pt "$out/pipeline-swiglu-layer47.pt"
git -C "$repo" rev-parse HEAD > "$out/commit.txt"
printf '%s\n' "$pci $render $card" > "$out/device.txt"
docker image inspect "$image" --format '{{.Id}}' > "$out/image.txt"
git -C "$repo" status --short > "$out/git-status.txt"

proof() { "$python" "$backend/tools/attention_build.py" "$1" "$out" "${@:2}"; }
if [[ -n "$tested" ]]; then proof stage "$tested"; fi
container=''
label="bw1000-$$-$(date +%s)"
cleanup() {
    if [[ -n "$container" ]] &&
        [[ $(docker inspect --format '{{index .Config.Labels "org.flagos.experiment"}}' "$container" 2>/dev/null || true) == "$label" ]]; then
        docker stop -t 12 "$container" >/dev/null
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

docker_case() {
    local name=$1 mode=$2
    shift 2
    local python_path flags=()
    wait_idle
    container="flagos-$label-$name"
    if [[ "$mode" == official ]]; then
        python_path=/frozen/baseline
        flags+=(-v "$baseline/baseline/tuned_fmoe_asm_shuffle.csv:$aiter_csv:ro" -e BW1000_AUDIT_AITER=1)
    else
        python_path=/work:/frozen:/frozen/source:/frozen/baseline:/frozen/compiler
        flags+=(-v "$resources/compiler:/frozen/compiler:ro" -e TRITON_CACHE_DIR=/work/triton-cache)
    fi
    printf 'Running %s on %s in %s\n' "$name" "$pci" "$out"
    if ! timeout --kill-after=20s 25m docker run --rm --pull=never --network none \
        --name "$container" --label "org.flagos.experiment=$label" \
        --device=/dev/kfd --device="$render" --device="$card" \
        -v /opt/hyhal:/opt/hyhal:ro -v "$out:/work" -v "$models:/models:ro" \
        -v "$repo:/frozen/source:ro" -v "$baseline/baseline:/frozen/baseline:ro" \
        -v "$baseline/portable_runtime.py:/frozen/portable_runtime.py:ro" \
        -v "$resources/fixtures:/fixtures:ro" --shm-size=8g --workdir /work \
        -e "PYTHONPATH=$python_path" -e "BW1000_EXPECTED_PCI_BUS=$pci_bus" \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_HOST_IP=127.0.0.1 \
        -e VLLM_HCU_USE_PD_SPLIT=1 -e VLLM_HCU_USE_CUSTOM_FLASH_ATTN=1 \
        -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 -e VLLM_ROCM_MOE_PADDING=0 \
        -e BW1000_PAGE_DECODE=1 -e BW1000_FUSED_DECODE_O=1 -e BW1000_O_QUANT_WARPS=4 \
        -e BW1000_FUSED_DECODE_QUERY=0 "${flags[@]}" \
        --entrypoint python3 "$image" -u "$@" > "$out/$name.log" 2>&1; then
        tail -n 24 "$out/$name.log" >&2
        fail "Replay $name failed. Full log: $out/$name.log"
    fi
    cleanup
    container=''
}

model=/models/Qwen3-30B-A3B-Instruct-2507
recipe=/work/prefill-r18-qkv-closed-recipe.json
case "$action" in
    pair)
        docker_case bf16 official /frozen/baseline/bw1000_official_aiter_graph.py \
            --model "$model" --tokenizer "$model" --trajectory /frozen/baseline/trajectory.json \
            --arm bf16 --warmup 1 --repeats 5 --output /work/bf16.json
        docker_case w8a8 custom /work/replay_decode_load_ab.py \
            --mode packed_k --rounds 5 --recipe "$recipe" --out /work/w8a8.json
        "$python" "$backend/tools/compare.py" "$baseline/evidence" "$out" --only pair \
            | tee "$out/pair-summary.txt"
        ;;
    operators)
        if [[ "$#" -eq 0 ]]; then set -- gemm attention softmax rmsnorm swiglu; fi
        for op in "$@"; do
            case "$op" in
                gemm)
                    docker_case gemm custom /work/sweep.py gemm --out /work/gemm.json
                    ;;
                attention)
                    docker_case attention custom /work/attention_wave_softmax_probe.py \
                        --fragment-pairs "${loader[@]}" --variants 123 --fp16-vendor --oracle --missing-page \
                        --replay /fixtures/pipeline-attention-layer47.pt --keys 32768 --out /work/attention.json
                    ;;
                softmax)
                    docker_case softmax custom /work/bench_softmax_frozen.py softmax --out /work/softmax.json
                    ;;
                rmsnorm)
                    for repeat in 'a 741151' 'b 141871'; do
                        read -r suffix seed <<< "$repeat"
                        docker_case "rmsnorm-$suffix" custom /work/rms_real_lds_slots.py \
                            --capture /fixtures/rms-real-capture.json --tensors /fixtures/r27-real-rms-tensors \
                            --variant ctas --mode single_row_full_mask --rounds 151 --seed "$seed" \
                            --out "/work/rmsnorm-$suffix.json"
                    done
                    ;;
                swiglu)
                    docker_case swiglu custom /work/verify_swiglu_entry.py
                    ;;
                *) fail "Unknown operator: $op" ;;
            esac
        done
        "$python" "$backend/tools/compare.py" "$baseline/evidence" "$out" --only operators --ops "$@" \
            | tee "$out/operator-summary.txt"
        if [[ "$build" == 1 ]]; then proof record; fi
        ;;
    profile)
        docker_case profile custom /work/graph_qkv_closed_check.py \
            --worker-module bw1000_decode_load_worker --profile-audit-class bw1000_decode_load_worker.Audit \
            --control-recipe "$recipe" --repeats 1 --profile-path /work/trace.json --out /work/profile.json
        "$python" "$backend/tools/summarize_ffn_profile.py" --run "$out" --prefix profile --trace "$out/trace.json" --out "$out/module-times.json"
        ;;
    capture-rms)
        docker_case capture-rms custom /work/rms_real_capture.py \
            --recipe "$recipe" --destination /work/rms-inputs --out /work/rms-capture.json
        ;;
esac
printf 'Results in %s\n' "$out"

if [[ "$action" == pair || "$action" == profile ]]; then proof verify; fi
