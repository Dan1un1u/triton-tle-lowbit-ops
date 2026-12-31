#!/usr/bin/env bash
# One panel, one fresh engine. No creation of external files except the
# private vLLM stage and the chosen result directory. Set P, R, BOARD first.
set -euo pipefail
umask 077
: "${P:?Orbit input}" "${BOARD:?pick a free physical board}" "${R:?successful reproduce directory}"
if (( $# < 3 )); then
    echo 'panel_arm.sh <output-dir> <panel-dir> <bf16|w8a8|base|candidate-name> [flags...]' >&2
    exit 2
fi
here=$(dirname "$(realpath "$0")")
mkdir "$1"
out=$(realpath -e "$1")
suite=$(realpath -e "$2")
arm=$3
shift 3
# The arm, panel and mode are explicit. Avoid unintended overrides in extra args.
for opt in "$@"; do
    case "$opt" in
        --panel|--panel=*|--candidate|--candidate=*|--mode|--mode=*|--board|--board=*)
            echo "duplicate control option $opt" >&2
            exit 2
            ;;
    esac
done
case "$arm" in
    bf16|w8a8) : "${ASSETS:?location of task materials}"
        bash "$here/run_control.sh" "$arm" --panel "$suite" "$@" 2>&1 | tee "$out/run.log" ;;
    *)  bash "$here/run_moe.sh" --mode panel --panel "$suite" --candidate "$arm" "$@" 2>&1 | tee "$out/run.log" ;;
esac
root=$(awk '/^STAGED / {print $2}' "$out/run.log")
test -d "$root"
printf '%s\n' "$root" > "$out/root.path"
bash "$here/score.sh" "$root" "$suite" "$arm" "$out/score.json"
echo "SUMMARY $out/score.json"
