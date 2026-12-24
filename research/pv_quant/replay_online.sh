#!/usr/bin/env bash
# One run, one private directory. No edits to the user's checkout or the image.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
frozen=3a9fe8294e7a8cf4093a332083e8f65a12136090
if [[ -z ${PV_REPO:-} ]]; then
    PV_REPO=$(git -C "$here" rev-parse --show-toplevel)
fi
export PV_REPO FLAGOS_T150_ROOT="$root"
test -d "$root/reports"
git -C "$PV_REPO" cat-file -e "$frozen^{commit}"
action=${1:?Expected bf16, model, teacher, diagnostic, recall-bf16, recall, capture, boundary, verify, time, ablate, layout, range or causal}
shift
case "$action" in
    bf16|model|teacher|diagnostic|capture|recall-bf16|recall)
        diepair=${FLAGOS_T150_DEVICES:?Choose two idle dies on one board}
        [[ $diepair =~ ^([0-9]+),([0-9]+)$ ]]
        a=${BASH_REMATCH[1]}
        b=${BASH_REMATCH[2]}
        ((a%2 == 0 && b == a+1)) || { echo 'Expected adjacent dies, even then odd' >&2; exit 2; }
        for dev in "$a" "$b"; do
            ixsmi -i "$dev" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits \
            | awk -F, 'NR==1 && $1+0<128 && $2+0==0 {ok=1} END {exit !ok}'
        done
        ;;
    boundary|verify|time|ablate|layout|range|causal)
        : "${PV_DIE:?Choose one idle die}"
        if [[ "$action" != boundary ]]; then
            : "${PV_INPUTS:?Use a capture directory}"
            [[ "$PV_INPUTS" = /* && -d "$PV_INPUTS" ]]
        fi
        ;;
    *) echo "Unknown action $action" >&2; exit 2;;
esac
job=$(mktemp -d "$root/reports/pvnext-XXXXXXXX")
echo "RUN_DIR=$job"
cp "$here"/*.py "$here"/*.sh "$job/"
cd "$job"
printf '%s\n' "$frozen" > base.txt
tag=$(basename "$PWD"|tr '[:upper:]' '[:lower:]')
unset PV_DIAGNOSTIC PV_TEACHER_EXPORT PV_RECALL
if [[ $action == recall-bf16 || $action == recall ]]; then
    unset PV_LIVE_ARMS PV_TEACHER_DIR
    export PV_RECALL=1
    export PV_RECALL_SUITE=${PV_RECALL_SUITE:-0}
    [[ $PV_RECALL_SUITE =~ ^[0-8]$ ]]
    cases=24
    if [[ $PV_RECALL_SUITE != 0 ]]; then cases=32; fi
    if [[ -n ${PV_RECALL_PART:-} ]]; then
        [[ $action == recall && $PV_RECALL_SUITE =~ ^[78]$ && $PV_RECALL_PART =~ ^[01]$ ]]
        cases=16
    fi
    if [[ $action == recall-bf16 ]]; then
        action=bf16; set -- "$cases"
    else
        action=model; set -- "${1:-frozen,full_pilot,full_wide,full_wide45,repeat}" "$cases"
    fi
fi
case "$action" in
    bf16|teacher)
        echo "DATA_DIR=$root/reports/$tag-bf16"
        if [[ $action == teacher ]]; then export PV_TEACHER_EXPORT=1; fi
        bash bf16_control.sh "${1:-8}" | tee result.jsonl
        ;;
    model|diagnostic)
        echo "DATA_DIR=$root/reports/$tag-ab"
        if [[ $action == diagnostic ]]; then
            : "${PV_TEACHER_DIR:?Use the DATA_DIR from teacher}"
            export PV_DIAGNOSTIC=1
        fi
        bash run_ab.sh "${1:-frozen,full_pilot}" "${2:-8}" | tee result.jsonl
        ;;
    capture)
        echo "DATA_DIR=$root/reports/$tag-capture"
        unset PV_ONLY16 PV_ONLY8
        PV_CAPTURE_FULL=1 PV_ALL_CHUNKS=1 PV_PROMPT=${1:-benchmark} bash capture.sh
        ;;
    *)
        mkdir frozen
        git -C "$PV_REPO" archive "$frozen" | tar -xC frozen
        export PV_SOURCE="$job/frozen"
        export PV_INPUTS=${PV_INPUTS:-"$job"}
        case "$action" in
            boundary) bash online.sh boundary "${1:-pilot,edges}";;
            ablate) bash online.sh ablate "$@";;
            range)
                checks=(24576,1,16 24576,0,47 32768,0,16 32768,1,47)
                if [[ ${1:-pilot} == wide45 ]]; then checks+=(16384,0,16 16384,1,41); fi
                bash online.sh range "${1:-pilot}" "${checks[@]}";;
            causal|layout)
                kind=$action
                if [[ $kind == causal ]]; then kind=causality; fi
                bash online.sh "$kind" "${1:-pilot}" 8192,0,16 16384,1,16 16384,0,47 24576,1,16 24576,0,45 32768,0,16 32768,1,45 32768,1,47
                ;;
            verify|time)
                arms=${1:-pilot}
                if (($#)); then shift; fi
                if (($#==0)); then set -- first mid all; fi
                for grid in "$@"; do
                    [[ $grid == first || $grid == mid || $grid == all ]]
                    if [[ $action == verify ]]; then
                        bash online.sh verify "$arms" 1 "$grid"
                    else
                        bash online.sh "$arms" "$grid"
                    fi
                done
                ;;
        esac | tee result.jsonl
        ;;
esac
echo "RUN_DIR=$job"
