#!/usr/bin/env bash
# Run on the TianGai host with the frozen model, overlay, trajectory and Docker images.
set -euo pipefail
scope=${1:-swiglu}
[[ $# -le 1 && ( "$scope" == swiglu || "$scope" == full-layout ) ]] || { echo "Usage: bash $0 [swiglu|full-layout]" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
baseline="$root/baselines/qwen3-30b-tiangai150-20261204"
frozen=57f900dcea0206a31b7153f955b3c9768dd3477e
devices=${FLAGOS_T150_DEVICES:-0,1}
if ! [[ "$devices" =~ ^([0-9]+),([0-9]+)$ ]] || (( BASH_REMATCH[1] % 2 || BASH_REMATCH[2] != BASH_REMATCH[1] + 1 )); then
    echo "Select both logical dies of one TianGai board, e.g. FLAGOS_T150_DEVICES=0,1" >&2
    exit 2
fi
mkdir -p "$root/reports"
out=$(mktemp -d "$root/reports/swiglu-ab-XXXXXXXX")
echo "SwiGLU A/B reports: $out"
mkdir "$out/worker" "$out/package"
git -C "$out/worker" init -q
git -C "$out/worker" fetch -q "$baseline/tiangai150.bundle" refs/tags/qwen3-30b-tiangai150-baseline-20261204
git -C "$out/worker" checkout -q --detach FETCH_HEAD
test "$(git -C "$out/worker" rev-parse HEAD)" = "$frozen"

# Build this checkout, offline, with the exact Python used by the frozen model.
docker run --rm --network none --pull=never --entrypoint /bin/bash \
    -v "$repo:/candidate:ro" -v "$out/package:/package" f7ca2198aa97 -ec '
    mkdir /tmp/build && cd /tmp/build
    cp -r /candidate/{src,w4a8,setup.py,setup.cfg,pyproject.toml} .
    python3 -m pip wheel --no-index --no-deps --no-build-isolation -w /package .
    python3 -m pip install --no-index --no-deps --target /package/site /package/*.whl'

# Overlay only the benchmark harness. Both arms load identical frozen model code.
python3 - "$out/worker/qwen3_int8/bench_vllm_graph_32k.py" "$out/harness.py" <<'PY'
from pathlib import Path
import sys
src = Path(sys.argv[1]).read_text()
for marker, insertion in [
    ('    if portable:\n        from vllm_t150_portable import install',
     '    import swiglu_audit\n    swiglu_audit.install()\n'),
    ('        self.flagos_fixed_decode.begin()', '        swiglu_audit.begin(self.rank)\n'),
    ('        report = {\n            "rank": self.rank', '        swiglu_audit.finish(self.rank)\n'),
]:
    if src.count(marker) != 1:
        raise RuntimeError(f"frozen harness differs at {marker!r}")
    src = src.replace(marker, insertion + marker)
Path(sys.argv[2]).write_text(src)
full = src.replace("from vllm_t150_", "from lowbit_ops.integrations.vllm.tiangai150.vllm_t150_")
full = full.replace("from qwen3_int8.t150_prefill_attention import", "from lowbit_ops.backends.tiangai150.t150_prefill_attention import")
Path(sys.argv[2]).with_name("layout-harness.py").write_text(full)
PY

run_arm() {
    local run=$1 arm=$2 plugins=fl extra_path="" harness="$out/harness.py"
    local -a extra=()
    if [[ "$arm" == candidate ]]; then
        plugins=fl,lowbit_ops_t150_swiglu
        extra=(-v "$out/package/site:/candidate-site:ro")
        extra_path=:/candidate-site
        if [[ "$scope" == full-layout ]]; then
            plugins=fl
            harness="$out/layout-harness.py"
        fi
    fi
    mkdir "$out/$run"
    docker run --rm --network none --privileged --pid host --pull=never --entrypoint /bin/bash f7ca2198aa97 -lc '
        set -eu
        for die in ${1/,/ }; do
            row=$(ixsmi -i "$die" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
            [[ "$row" =~ ^[[:space:]]*([0-9]+),[[:space:]]*([0-9]+)[[:space:]]*$ ]] || { echo "Unreadable die $die: $row" >&2; exit 2; }
            if (( BASH_REMATCH[1] > 128 || BASH_REMATCH[2] != 0 )); then echo "Busy die $die: $row"; exit 2; fi
        done' _ "$devices"
    echo "$run: $arm, visible dies $devices, VLLM_PLUGINS=$plugins"
    docker run --rm --network none --privileged --pid host --shm-size 8g --pull=never \
        -e "CUDA_VISIBLE_DEVICES=$devices" -e "VLLM_PLUGINS=$plugins" -e "SWIGLU_ARM=$arm" \
        -e VLLM_HOST_IP=127.0.0.1 -e USE_FLAGTUNE=0 -e FLAGTREE_BACKEND=iluvatar \
        -e USE_FLAGGEMS=0 -e FLAGOS_T150_PORTABLE=1 -e FLAGOS_T150_IXFORMER=1 \
        -e FLAGOS_T150_PREFILL_TILE=256x128 -e FLAGOS_T150_SPECIALIZED_PREFILL=1 \
        -e FLAGOS_T150_SPECIALIZED_DECODE=1 -e FLAGOS_T150_SPECIALIZED_MOE=1 \
        -e FLAGOS_T150_TRANSPOSED_V=1 -e FLAGOS_PREFILL_RECORD_GUARD=1 \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
        -v "$baseline/overlay/site:/vllm-stack:ro" \
        -v "$out/worker/qwen3_int8/vllm_t150_reference_ops.py:/vllm-stack/vllm_fl/dispatch/backends/reference/register_ops.py:ro" \
        -v "$root/models/float:/models/float:ro" -v "$root/models/w8a8-ms:/models/int8:ro" \
        -v "$out/worker:/work:ro" -v "$harness:/work/qwen3_int8/bench_vllm_graph_32k.py:ro" \
        -v "$here:/swiglu-audit:ro" -v "$out/$run:/reports" "${extra[@]}" \
        --workdir /work --entrypoint /bin/bash f7ca2198aa97 -lc '
        export PYTHONPATH="/vllm-stack:/work/qwen3_int8:/work:/swiglu-audit$1${PYTHONPATH:+:$PYTHONPATH}"
        exec python3 /work/qwen3_int8/bench_vllm_graph_32k.py --model /models/int8 --tokenizer /models/float \
            --trajectory /work/backends/tiangai150/baselines/qwen3-30b-20261204/trajectory.json \
            --arm w8a8 --compile-mode 0 --kv-blocks 258 --warmup 1 --repeats 4 --output /reports/requests.json' \
        _ "$extra_path" >"$out/$run/model.log" 2>&1 || { tail -n 40 "$out/$run/model.log" >&2; return 1; }
    grep FLAGOS_GRAPH_RESULT "$out/$run/model.log"
}

run_arm 1-frozen frozen
run_arm 2-candidate candidate
run_arm 3-candidate candidate
run_arm 4-frozen frozen
python3 "$here/summarize.py" "$out" "$devices" "$scope"
