#!/usr/bin/env bash
# Run one finite four-arm study (or one complete arm) on the selected free board.
# SRC may point to an earlier clean build containing its own sources.json.
set -euo pipefail
umask 077
if [[ $# -lt 3 || ( "$1" != a && "$1" != b ) ]]; then
    echo 'run_cohort.sh <a|b> <question-dir> <new-output-dir> [bf16|w8a8|base|route16] [--nz-root DIR] [--decode-link DIR [--link-pull-width COLUMNS]] [--plane-reuse MODE] [--blocked-vector MODE] [--gate-read N]' >&2
    exit 2
fi
group=$1
questions=$(realpath -e "$2")
dest=$(realpath -m "$3")
src=${SRC:-$(dirname "$(realpath -e "$0")")}
source "$src/study_env.sh"
: "${ASSETS:?set ASSETS to a local copy of the evaluation bundle}"
export ASSETS
test -r "$M/board_sample.py"
test -r "$BUILD/next/objects/objects.sha256"
test -r "$BUILD/next/mixed/index.json"
test -d "$questions"
# A member can use panel_arm.sh separately for different samples or a short test.
python3 -B - "$questions/panel.json" "$group" <<'PY'
import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_bytes())
assert p["per_task"]==96 and p["total"]==384
assert p["domains"]==["records","long","squad","hotpot"]
assert p["start"]=={"a":16,"b":112}[sys.argv[2]]
PY
order=(bf16 w8a8 base route16)
if [[ "$group" == b ]]; then
    order=(route16 base w8a8 bf16)
fi
shift 3
if [[ $# -gt 0 && "$1" != --* ]]; then
    case "$1" in
        bf16|w8a8|base|route16) order=("$1"); shift ;;
        *) echo 'unknown arm' >&2; exit 2 ;;
    esac
fi
nz=""
link=""
width=""
plane=""
blocked=""
depth=""
while (( $# ));do
    if (( $#<2 )) || [[ -z "$2" ]]; then echo "missing value for $1" >&2; exit 2;fi
    case "$1" in
        --nz-root) [[ -z "$nz" ]]; nz=$(realpath -e "$2") ;;
        --decode-link) [[ -z "$link" ]]; link=$(realpath -e "$2") ;;
        --link-pull-width) [[ -z "$width" && "$2" =~ ^(128|256|512)$ ]];width="$2" ;;
        --plane-reuse) [[ -z "$plane" && "$2" =~ ^(fill|front8|front16|back8|back16)$ ]];plane="$2" ;;
        --blocked-vector) [[ -z "$blocked" && "$2" =~ ^(pairs|shuffle|step)$ ]];blocked="$2" ;;
        --gate-read) [[ -z "$depth" && "$2" =~ ^(2|3|4|6)$ ]];depth="$2" ;;
        *) echo "unknown experiment option $1" >&2;exit 2 ;;
    esac
    shift 2
done
if [[ -n "$nz$link$width$plane$blocked$depth" && "${#order[@]}" == 1 && "${order[0]}" != route16 ]]; then
    echo "candidate options require the candidate" >&2
    exit 2
fi
if [[ -n "$nz" ]]; then
    python3 -B - "$nz/index.json" "$blocked" "$plane$blocked$depth" <<'PY'
import json,sys
with open(sys.argv[1]) as f: settings=json.load(f)["settings"]
if settings.get("weight_layout") not in ("nz-strided","nz-bulk"):
    raise ValueError("expected the NZ build")
if bool(sys.argv[2]) != (settings.get("load_mode") in ("tiles","tileskeep")):
    raise ValueError("blocked producer and consumer must be selected together")
if sys.argv[3] and (settings["weight_layout"]!="nz-bulk" or settings.get("widths")!=[512]):
    raise ValueError("controlled changes require a W512 paired NZ build")
PY
    found=0
    for k in "${!MOE_NEXT[@]}"; do
        if [[ "${MOE_NEXT[k]}" == --mixed-down ]];then
            MOE_NEXT[k+1]=$nz
            found=$((found+1))
        fi
    done
    [[ "$found" == 1 ]]
fi
if [[ -n "$link" ]]; then
    test -s "$link/small_peer.o" && test -s "$link/objects.sha256" || exit 2
    MOE_NEXT+=(--decode-link "$link" --link-lanes 2)
    if [[ -n "$width" ]]; then MOE_NEXT+=(--link-pull-width "$width");fi
elif [[ -n "$width" ]];then
    echo "--link-pull-width requires --decode-link" >&2
    exit 2
fi
if [[ -n "$plane$blocked$depth" ]]; then
    [[ -n "$nz" && -n "$link" && -n "$width" ]] || {
        echo "use --nz-root, --decode-link and --link-pull-width for a joint candidate" >&2;exit 2
    }
    MOE_NEXT+=(--down-policy late)
    if [[ -n "$plane" ]];then
        if [[ "$plane" != fill ]];then test -s "$BUILD/next/objects/moe_reclaim.o";fi
        MOE_NEXT+=(--plane-reuse "$plane")
    fi
    if [[ -n "$blocked" ]];then
        test -s "$nz/vector/blocked.o"
        MOE_NEXT+=(--blocked-vector "$blocked")
    fi
    if [[ -n "$depth" ]];then
        test -s "$BUILD/next/objects/moe_read.o"
        MOE_NEXT+=(--gate-read "$depth")
    fi
fi
mkdir "$dest"

one_arm() (
    set -euo pipefail
    local arm=$1 rc=0 reverse=0
    local stage="$dest/$arm"
    local observer_pid
    local opts=(--count 384)
    case "$arm" in
        bf16|w8a8) opts+=(--fixed 16) ;;
        base|route16) opts+=(--warmups 2) ;;
    esac
    if [[ "$arm" == w8a8 || "$arm" == route16 ]]; then reverse=1; fi
    if [[ "$group" == b ]]; then reverse=$((1-reverse)); fi
    if [[ "$reverse" == 1 ]]; then opts+=(--reverse); fi
    if [[ "$arm" == route16 ]]; then opts+=("${MOE_NEXT[@]}"); fi
    printf 'START %s %s %s\n' "$group" "$arm" "$(date -u +%FT%TZ)"
    python3 -B "$M/board_sample.py" "$stage.log" "$stage.rc" "$BOARD" --interval 25 \
        >"$stage-board.json" 2>"$stage-observer.log" &
    observer_pid=$!
    trap 'if [[ ! -e "$stage.rc" ]]; then echo 129 > "$stage.rc"; fi' EXIT
    bash "$M/panel_arm.sh" "$stage" "$questions" "$arm" "${opts[@]}" >"$stage.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$stage.rc"
    wait "$observer_pid"
    if [[ "$rc" != 0 ]]; then
        echo "Incomplete $arm. Review $stage.log" >&2
        exit "$rc"
    fi
    python3 -B - "$stage/score.json" "$stage-board.json" "$BOARD" "$arm" "$reverse" <<'PY'
import json,sys
from pathlib import Path
score,monitor=[json.loads(Path(n).read_bytes()) for n in sys.argv[1:3]]
assert score["board"]==monitor["board"]==int(sys.argv[3])
assert score["arm"]==sys.argv[4] and score["panel"]["reverse"]==bool(int(sys.argv[5]))
assert len(score["pairs"])==384
assert monitor["completed"] and monitor["dual_present"]>0
if monitor["conflict"] or monitor["uncertain"]:
    raise SystemExit("board observation needs review; keep the full arm and re-run separately")
print("DONE",score["arm"],[round(t,3) for t in score["median_ms"]],sum(score["correct"].values()))
PY
)

printf 'BOARD %s\n' "$BOARD"
for arm in "${order[@]}"; do
    one_arm "$arm"
done
