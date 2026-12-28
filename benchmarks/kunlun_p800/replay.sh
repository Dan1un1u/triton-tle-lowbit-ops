#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)

usage() {
    printf '%s\n' 'Usage: replay.sh prepare|bf16|w8a8|custom|profile RUN_DIR [REPEATS] [--bf16-json FILE]' >&2
    exit 2
}
(( $# >= 2 )) || usage
mode=$1
run=$2
shift 2

repeats=
if (( $# )) && [[ "$1" != --* ]]; then
    repeats=$1
    shift
fi
summary_args=()
if [[ "$mode" == custom && $# == 2 && "$1" == --bf16-json ]]; then
    bf16_json=$(realpath -e -- "$2")
    if [[ ! -f "$bf16_json" ]]; then
        printf 'Expected an official BF16 result file: %s\n' "$bf16_json" >&2
        exit 2
    fi
    summary_args=(--bf16-json "$bf16_json")
    shift 2
fi
(( $# == 0 )) || usage

prepare_current() {
    python3 "$here/stage.py" "$run"
    bash "$here/build_native.sh" "$run" p800_history_640_depth3 p800_critical_early_kv px_sample_pipe
}

case "$mode" in
    prepare)
        [[ -z "$repeats" ]] || usage
        prepare_current
        exit 0
        ;;
    bf16|w8a8) repeats=${repeats:-5}; tag="official-hot-$mode"; arm=$mode ;;
    custom) repeats=${repeats:-9}; tag=split-decode-query-scales-fused; arm=portable ;;
    profile)
        repeats=1
        tag=split-decode-route-scope-profile
        arm=portable
        # A K640 experiment must be prepared, built and tail-checked before
        # tracing. Keep instrumented and timed directories disjoint.
        if [[ -e "$run" && ( ! -f "$run/k640-build.json" || -n "$(find "$run/results" -type f -print -quit)" || -f "$run/profile-only" ) ]]; then
            printf '%s\n' 'Use a new run directory for profiler instrumentation.' >&2
            exit 2
        fi
        ;;
    *) usage ;;
esac
if [[ ! "$repeats" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Invalid repeat count: %s\n' "$repeats" >&2
    exit 2
fi

if [[ ! -e "$run" ]]; then
    if [[ "$arm" == portable ]]; then
        prepare_current
    else
        python3 "$here/stage.py" "$run"
    fi
fi
if [[ "$arm" == portable && ! -f "$run/p800_history_640_depth3.json" ]]; then
    bash "$here/tail.sh" timing "$run"
fi
python3 "$here/stage.py" --check "$run"
cd "$run"
if [[ "$mode" == custom || "$mode" == profile ]]; then
    python3 "$here/check_attention.py" before-model
fi
if [[ "$mode" == profile ]]; then
    touch profile-only
    python3 apply_scope_profile.py
else
    test ! -e profile-only
fi
test ! -e "results/$tag.json"
rc=0
bash "$here/run_arm.sh" "$PWD" "$arm" "$tag" "$repeats" "$mode" 2>&1 | tee "$tag.log" || rc=$?
printf '%s\n' "$rc" > "$tag.status"
if (( rc != 0 )); then exit "$rc"; fi
case "$mode" in
    custom)
        python3 "$here/check_attention.py" after-model
        python3 "$here/harness/verify_device_route_model.py" --repeats "$repeats" "${summary_args[@]}"
        ;;
    profile)
        python3 collect_current_paired_phases.py portable "traces/$tag.device.json" profile-phases.json
        python3 summarize_current_host_scopes.py "traces/$tag.device.json" > host-scopes.json
        ;;
esac
printf 'P800 replay result: %s/results/%s.json\n' "$PWD" "$tag"
