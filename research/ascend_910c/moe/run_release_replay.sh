#!/usr/bin/env bash
# Replay four-slice Down changes from a private build, including the dense output.
set -euo pipefail
umask 077
src=$(dirname "$(realpath -e "$0")")
source "$src/study_env.sh"
if (( $# < 4 ));then
    echo 'run_release_replay.sh ROUTES FRESH_DIR DOWN_ROOT --plane-reuse MODE [--blocked-vector SUFFIX] [--layers 0 1 ...] [--reps N]' >&2
    exit 2
fi
routes=$(realpath -e "$1")
mkdir "$2"
root=$(realpath -e "$2")
export MOE_REFERENCE_211="$MOE_NZ_ROOT"
MOE_MIXED_DOWN=$(realpath -e "$3")
export MOE_MIXED_DOWN
shift 3
opts=()
layers=()
reps=36
active=""
blocked=""
while (( $# ));do
    (( $#>=2 )) || exit 2
    case "$1" in
        --layers)
            (( ${#layers[@]}==0 )) || exit 2
            shift
            while (( $# )) && [[ "$1" != --* ]]; do
                [[ "$1" =~ ^(0|[1-9]|[1-3][0-9]|4[0-7])$ ]] || exit 2
                [[ " ${layers[*]} " != *" $1 "* ]] || exit 2
                layers+=("$1")
                shift
            done
            (( ${#layers[@]} )) || exit 2
            continue ;;
        --reps)
            [[ "$2" =~ ^[1-9][0-9]*$ ]] && (( $2>=2 )) || exit 2
            reps=$2
            shift 2
            continue ;;
        --plane-reuse)
            [[ -z "$active" && "$2" =~ ^(front8|back8|front16|back16|fill)$ ]] || exit 2
            active=$2
            if [[ "$2" != fill ]];then test -s "$BUILD/next/objects/moe_reclaim.o";fi
            ;;
        --blocked-vector)
            [[ -z "$blocked" && "$2" =~ ^(step|shuffle|pairs)$ ]] || exit 2
            blocked=$2
            test -s "$MOE_MIXED_DOWN/vector/blocked.o"
            ;;
        *) echo "unrecognized release setting $1" >&2;exit 2 ;;
    esac
    opts+=("$1" "$2")
    shift 2
done
if (( ${#layers[@]}==0 )); then layers=(20 0 2 47);fi
[[ -n "$active$blocked" ]] || { echo "choose a routed or workspace variant" >&2;exit 2; }
python3 -B - "$MOE_MIXED_DOWN/index.json" "$blocked" <<'PY'
import json,sys
cfg=json.load(open(sys.argv[1]))["settings"]
assert cfg["weight_layout"]=="nz-bulk" and cfg["widths"]==[512]
assert bool(sys.argv[2])==(cfg.get("load_mode") in ("tiles","tileskeep"))
PY
cmp "$M/sources.json" "$BUILD/next/sources.json"
cp "$M/sources.json" "$root/sources.json"
for label in graph vendor;do
    if [[ "$label" == graph ]];then
        args=(--subgraph route16)
    else
        args=(--vendor nz --standalone-swiglu --fold-tp)
    fi
    bash "$M/micro.sh" "$routes" "$BUILD/next/objects" "$root/$label" \
        "${args[@]}" --operator-graph --vector skew256 --down-stripes 4 \
        --layers "${layers[@]}" --reps "$reps" --inner 2 "${opts[@]}"
    python3 -B "$M/summarize_micro.py" "$root/$label" "$root/$label.json"
done
