#!/usr/bin/env bash
# Finite paired cohorts. Start the per-job observer before the first worker.
set -euo pipefail
umask 077
if (( $#<3 )); then
    echo "release_panels.sh NEW_PREFIX FIRST_QUESTIONS SECOND_QUESTIONS [--with-211] [recipe options]" >&2
    exit 2
fi
here=$(dirname "$(realpath -e "$0")")
source "$here/study_env.sh"
source "$here/select_release.sh"
: "${ASSETS:?evaluation assets}"
prefix=$(realpath -m "$1")
first=$(realpath -e "$2")
second=$(realpath -e "$3")
shift 3
side=0
if [[ "${1:-}" == --with-211 ]]; then side=1; shift; fi
moe_select_release "$@"
export SRC="$M" ASSETS
[[ -s "$M/memory_sample.py" && "$first" != "$second" ]]
[[ -s "$first/panel.json" && -s "$second/panel.json" ]]
for suffix in a b a211 b211 -proc.json -proc.log -complete; do
    if [[ -e "$prefix$suffix" || -L "$prefix$suffix" ]]; then
        echo "use a new output prefix" >&2
        exit 2
    fi
done
logs=()
for arm in bf16 w8a8 base route16; do logs+=("${prefix}a/$arm.log"); done
if (( side )); then
    logs+=("${prefix}a211/route16.log" "${prefix}b211/route16.log")
fi
for arm in route16 base w8a8 bf16; do logs+=("${prefix}b/$arm.log"); done
set -o noclobber
python3 -B "$M/memory_sample.py" "$BOARD" "$prefix-complete" "${logs[@]}" \
    >"$prefix-proc.json" 2>"$prefix-proc.log" &
watcher=$!
trap 'echo $? > "$prefix-complete"; wait "$watcher" || :' EXIT
bash "$M/run_cohort.sh" a "$first" "${prefix}a" "${MOE_NATURAL[@]}"
if (( side )); then
    bash "$M/run_cohort.sh" a "$first" "${prefix}a211" route16 "${MOE_COHORT[@]}"
    bash "$M/run_cohort.sh" b "$second" "${prefix}b211" route16 "${MOE_COHORT[@]}"
fi
bash "$M/run_cohort.sh" b "$second" "${prefix}b" "${MOE_NATURAL[@]}"
wait "$watcher"
trap - EXIT
python3 -B - "$prefix-proc.json" "$BOARD" "$side" <<'PY'
import json,sys
report=json.load(open(sys.argv[1]))
assert report["board"]==int(sys.argv[2]) and len(report["runs"])==8+2*int(sys.argv[3])
for run in report["runs"]:
    assert run["succeeded"] and any(None not in v[1:] for v in run["samples"])
PY
echo 0 > "$prefix-complete"
