#!/usr/bin/env bash
# Run exactly one phase. All folders are per user, per board and per trial.
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: $0 NEW_RESULT_ROOT base|fixed|check|curve|trace|panel|score|lead|answers" >&2; exit 2; }
S=$(cd "$(dirname "$0")" && pwd)
R=$(dirname "$S")
out=$(realpath -m "$1")
cd "$R/../.."
phase=$2
export P800_TIMEOUT_SECONDS=14400
candidate=prefix-live-local
short=(bf16 w8a8 early-flags "$candidate")
case_run() {
    python3 -B "$R/replay_case.py" "$1" "$out/$1" "$2" --official-repeats 9
}
measure() {
    local arm=$1 label=$2
    shift 2
    bash "$S/lengths.sh" "$out/$arm" "$label" "$@"
}
fresh() {
    for f in "$@"; do
        if [[ -e "$f" || -L "$f" ]]; then
            echo "already present: $f" >&2
            exit 2
        fi
    done
}
if [[ $phase != score ]]; then
    : "$P800_DEVICE" "$P800_UUID" "$P800_MODEL_DIR" "$P800_TAIL_FIXTURES" "$P800_FLAGTREE_DIR"
fi
case $phase in
base)
    fresh "$out"
    mkdir -p "$out"
    for arm in frozen aa bf16 w8a8; do
        case_run "$arm" prepare
        case_run "$arm" fixed
    done
    ;;
fixed)
    : "$PV_PAGES_DIR"
    for arm in frozen aa bf16 w8a8; do test -s "$out/$arm/fixed.json"; done
    fresh "$out/early-flags" "$out/$candidate" "$out/fixed_lengths.json"
    for arm in early-flags "$candidate"; do
        case_run "$arm" prepare
        case_run "$arm" fixed
        case_run "$arm" boundary
    done
    set --
    for arm in "${short[@]}"; do
        measure "$arm" length_fixed 9
        set -- "$@" "$arm=$out/$arm/run/results/length_fixed.json"
    done
    python3 -B "$S/score_lengths.py" --run-dir "$out" "$out/fixed_lengths.json" "$@"
    ;;
check)
    for arm in early-flags "$candidate"; do measure "$arm" length_check 1 logits; done
    python3 -B "$S/prefix_logits.py" compare "$out/early-flags/run/results/length_check.json" "$out/$candidate/run/results/length_check.json"
    measure "$candidate" length_numeric 1 numeric
    ;;
curve)
    fresh "$out/curve.json" "$out/curve.md"
    set --
    for arm in "$candidate" w8a8 bf16; do
        measure "$arm" length_curve 9 curve
        set -- "$@" "$arm=$out/$arm/run/results/length_curve.json"
    done
    python3 -B "$S/token_curve.py" collect "$out" "$out/curve.json" "$@"
    ;;
lead)
    fresh "$out/lead.json" "$out/lead.md"
    proof="$out/$candidate/run/results/length_check.json"
    test -s "$proof"
    measure "$candidate" length_lead 8 lead
    python3 -B "$S/lead_score.py" "$out/$candidate/run/results/length_lead.json" "$out/lead.json" "$out/$candidate" "$proof"
    ;;
answers)
    : "$PV_CASES"
    fresh "$out/answers.json" "$out/answers.md" "$out/answer-depth.md"
    test -s "$out/ci.json"
    test -s "$out/ledger.json"
    test -s "$out/fixed_lengths.json"
    set --
    for arm in "$candidate" bf16 w8a8; do
        measure "$arm" length_answers 1 answers96
        set -- "$@" "$arm=$out/$arm/run/results/length_answers.json"
    done
    python3 -B "$S/answer_timing.py" "$out/ledger.json" "$out/fixed_lengths.json" "$out/answers.json" "$@"
    python3 -B "$S/answer_depth.py" "$out/ledger.json" "$out/answers.json" "$out/ci.json" "$out/answer-depth.md"
    ;;
trace)
    fresh "$out/attention.json" "$out/attention.md"
    for arm in "$candidate" w8a8 bf16; do
        measure "$arm" length_prof 1 profile
        measure "$arm" length_prof_full 1 profile32
    done
    python3 -B "$S/vendor_layers.py" "$out/attention.json" --fixed "$out/fixed_lengths.json" \
        --tag "$candidate" --candidate "$out/$candidate/run/results/"{length_prof,length_prof_full}.raw.json \
        --bf16 "$out/bf16/run/results/"{length_prof,length_prof_full}.raw.json \
        --w8a8 "$out/w8a8/run/results/"{length_prof,length_prof_full}.raw.json
    ;;
panel)
    : "$PV_CASES"
    test -s "$out/fixed_lengths.json"
    for arm in w8a8 bf16 "$candidate"; do
        python3 -B "$S/timed_qa.py" "$out/$arm" length_qa 384
    done
    ;;
score)
    : "$PV_CASES"
    fresh "$out/"{ledger.json,ci.json,budget.json,budget.md,cost.md}
    set --
    for arm in bf16 w8a8 "$candidate"; do
        set -- "$@" "$arm=$out/$arm/run/results/length_qa.json"
    done
    python3 -B "$S/score_panel.py" "$out/ledger.json" "$@" --fixed "$out/fixed_lengths.json"
    python3 -B "$S/panel_precision.py" "$out/ledger.json" "$out/ci.json" --inputs "$PV_CASES/fresh1/inputs"
    python3 -B "$S/panel_budget.py" "$out/ledger.json" "$out/budget.json"
    python3 -B - "$S" "$out" <<'PY'
from pathlib import Path
import json, sys
sys.path.insert(0,sys.argv[1])
from timed_qa import report
root=Path(sys.argv[2])
data=json.loads((root/"ledger.json").read_bytes())
clocks={k:json.loads((root/k/"run/results/length_qa.clock.json").read_bytes()) for k in data["measure"]}
(root/"cost.md").write_bytes(report(data,clocks).encode())
PY
    ;;
*)
    echo "unknown phase: $phase" >&2
    exit 2
    ;;
esac
