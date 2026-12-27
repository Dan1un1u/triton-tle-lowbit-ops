#!/usr/bin/env bash
# Extra diagnostic, only on trials which have already passed a fixed 32K run.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
base=$(realpath "$1")
trial="$base/run"
label=$2
rounds=$3
size=${4:-0}
span=8192
lead_check=no
if [[ $size == lead ]]; then
    [[ "$rounds" == 1 || "$rounds" == 4 || "$rounds" == 8 ]]
    lead_check=yes
    size=0
fi
curve_check=no
# Separate observer diagnostic. Keep all 128 generated tokens and collect
# their existing engine stamps, with the same natural prompts and scoring.
if [[ $size == answers96 ]]; then
    [[ "$rounds" == 1 ]]
    curve_check=yes
    size=96
fi
if [[ $size == curve ]]; then
    [[ "$rounds" == 1 || "$rounds" == 9 ]]
    curve_check=yes
    size=0
fi
if [[ $size == width || $size == moves ]]; then
    options=()
    if [[ $size == moves ]]; then options=(--moves); fi
    : "${PV_WIDE_CASE:?need paired prefix-live-wide directory}"
    [[ "$rounds" == 1 || "$rounds" == 4 || "$rounds" == 8 ]]
    width_check=yes
    size=0
else
    width_check=no
fi
if [[ $size == profile32 ]]; then
    span=32768
    size=profile
fi
mount=""; if [[ $size != 0 && $size != profile && $size != logits && $size != numeric ]]; then
    : "${PV_CASES:?directory with T150 cases}"
    mount="-v $PV_CASES:/cases:ro"
fi
[[ "$label" =~ ^length_[a-zA-Z0-9_]+$ && ! -e "$trial/$label" && ! -e "$trial/results/$label.json" ]]
test -f "$base/fixed.json"
export PV_BENCH="$base/source/benchmarks/kunlun_p800"
arm=$(python3 -B -c '
from pathlib import Path
import json,sys,hashlib
p=Path(sys.argv[1])
cfg=json.loads((p/"case.json").read_text())
v=json.loads((p/"fixed.json").read_text())["formal"]
assert cfg["board"]==v["board"] and v["n"]==9
if cfg["case"] in {"bf16","w8a8"}:
    print(cfg["case"])
else:
    assert cfg["case"] in {"early-flags","early-flags0","prefix-stream","prefix-count","prefix-live","prefix-live2","prefix-live-pair","prefix-live-wide","prefix-live-io","prefix-live-local"}
    for k,name in [("early_sha","p800_critical_early_kv"),("k640","long_variant/p800_history_640_depth3")]:
        assert hashlib.sha256((p/"run"/(name+".xpubin")).read_bytes()).hexdigest()==v[k]
    if cfg["case"].startswith("prefix-live"):
        assert v["live_decode"]["plans"]==2 and v["live_decode"]["calls"]==96
    if "prefill_inputs_sha256" in v:
        assert v["live_decode"]["pairs"]==96
        for name,value in v["prefill_inputs_sha256"].items():
            assert Path(name).name==name and hashlib.sha256((p/"run"/name).read_bytes()).hexdigest()==value
    if cfg["case"] in ("prefix-live-io","prefix-live-local"):
        expected=96 if cfg["case"]=="prefix-live-io" else 0
        assert v["prefix_io"]==[expected,96,192] and len(v["prefix_io_sha256"])==9
        for name,value in v["prefix_io_sha256"].items():
            file=(p/"run"/name).resolve()
            assert (p/"run").resolve() in file.parents and hashlib.sha256(file.read_bytes()).hexdigest()==value
    if "sampler_sha" in v:
        assert hashlib.sha256((p/"run"/"px_sample_pipe.xpubin").read_bytes()).hexdigest()==v["sampler_sha"]
    print("portable")
' "$base")
python3 -B "$PV_BENCH/stage.py" --check "$trial"
python3 -B "$src/stage_lengths.py" "$trial" "$arm" "$label"
if [[ $size != 0 && $size != profile && $size != logits && $size != numeric ]]; then
    python3 -B "$src/stage_qa_lengths.py" "$trial/$label" "$PV_CASES/ref" "$arm" "$size"
fi
# Restrict changes to this one driver. All environment and graph choices
# are inherited from the original run_arm.sh in the prepared case.
sed -e 's#^here=.*#here=$PV_BENCH#' \
    -e "s@-v \"\$P800_MODEL_DIR:/models:ro\"@$mount -v \"\$P800_MODEL_DIR:/models:ro\"@" \
    -e 's#^tracing=1#tracing=0#' \
    -e "s#PYTHONPATH=/flagtree:/probe/shared:/probe#PYTHONPATH=/flagtree:/probe/$label:/probe/$label/shared:/probe#" \
    -e "s#PYTHONPATH=/probe/official#PYTHONPATH=/probe/$label:/probe/official#" \
    -e "s#/probe/official/model_timeline_official.py#/probe/$label/model_timeline_official.py#" \
    -e "s#/probe/model_timeline.py#/probe/$label/model_timeline.py#" \
    "$PV_BENCH/run_arm.sh" > "$trial/$label/run.sh"
if [[ -n ${PV_SAME_PAGES:-} ]]; then
    [[ $arm == portable && $size == 384 && $rounds == 1 && $lead_check == no && $curve_check == no && $width_check == no ]]
    [[ -z ${PV_CONSUMER_PLAN:-} && -z ${PV_CONSUMER_COMPLEMENT:-} ]]
    python3 -B "$src/../consumer_study/same_pages.py" "$trial" "$label" "$PV_SAME_PAGES"
    bash "$trial/$label/run.sh" "$trial" "$arm" "$label" "$rounds" prefix
elif [[ -n ${PV_CONSUMER_PLAN:-} ]]; then
    [[ $arm == portable && $lead_check == no && $curve_check == no && $width_check == no ]]
    if [[ $size == 384 ]]; then
        : "${PV_CONSUMER_COMPLEMENT:?need paired 96-case crossover before complement}"
        [[ -f "$PV_CONSUMER_COMPLEMENT" && $rounds == 1 ]]
    else
        [[ $size == 0 || $size == 96 ]]
    fi
    python3 -B "$src/../consumer_study/common_engine.py" "$trial" "$label" "$PV_CONSUMER_PLAN" "$size"
    bash "$trial/$label/run.sh" "$trial" "$arm" "$label" "$rounds" prefix
elif [[ $lead_check == yes ]]; then
    [[ $arm == portable ]]
    python3 -B "$src/lead_guard.py" "$trial" "$label"
    bash "$trial/$label/run.sh" "$trial" "$arm" "$label" "$rounds" prefix
elif [[ $curve_check == yes ]]; then
    python3 -B "$src/token_curve.py" stage "$trial/$label"
    bash "$trial/$label/run.sh" "$trial" "$arm" "$label" "$rounds" prefix
elif [[ $width_check == yes ]]; then
    [[ $arm == portable ]]
    python3 -B "$src/width_compare.py" "$trial" "$PV_WIDE_CASE" "$label" "${options[@]}"
    bash "$trial/$label/run.sh" "$trial" "$arm" "$label" "$rounds" prefix
elif [[ $size == numeric ]]; then
    [[ $arm == portable ]]
    python3 -B "$src/decode_verify.py" "$trial" "$label"
    bash "$trial/$label/run.sh" "$trial" "$arm" "$label" "$rounds" prefix
elif [[ $size == logits ]]; then
    [[ $arm == portable ]]
    python3 -B "$src/prefix_logits.py" stage "$trial" "$label"
    bash "$trial/$label/run.sh" "$trial" "$arm" "$label" "$rounds" prefix
elif [[ $size == profile ]]; then
    echo "$span" > "$trial/$label/trace_first"
    mkdir -p "$trial/traces"
    python3 -B "$src/profile_lengths.py" stage "$trial" "$arm" "$label"
    bash "$trial/$label/run.sh" "$trial" "$arm" "$label" "$rounds" profile
    python3 -B "$src/profile_lengths.py" collect "$trial" "$arm" "$label"
else
    bash "$trial/$label/run.sh" "$trial" "$arm" "$label" "$rounds" prefix
fi
