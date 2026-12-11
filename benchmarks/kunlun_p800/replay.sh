#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if (( $# < 2 || $# > 3 )); then
    printf '%s\n' 'Usage: replay.sh prepare|bf16|w8a8|custom|profile RUN_DIR [REPEATS]' >&2
    exit 2
fi
mode=$1
run=$2
case "$mode" in
    prepare) exec python3 "$here/stage.py" "$run" ;;
    bf16|w8a8|custom|profile) ;;
    *) printf 'Unknown P800 replay mode: %s\n' "$mode" >&2; exit 2 ;;
esac
if [[ "$mode" == profile && -e "$run" ]]; then
    printf '%s\n' 'Use a new run directory for profiler instrumentation.' >&2
    exit 2
fi
if [[ ! -e "$run" ]]; then python3 "$here/stage.py" "$run"; fi
cd "$run"
test -f replay-source.json

case "$mode" in
    bf16|w8a8) repeats=${3:-5}; tag="official-hot-$mode"; arm=$mode ;;
    custom) repeats=${3:-9}; tag=split-decode-query-scales-fused; arm=portable ;;
    profile)
        repeats=1
        tag=split-decode-route-scope-profile
        arm=portable
        python3 apply_scope_profile.py
        ;;
esac
if [[ ! "$repeats" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Invalid repeat count: %s\n' "$repeats" >&2
    exit 2
fi
test ! -e "results/$tag.json"
rc=0
bash "$here/run_arm.sh" "$PWD" "$arm" "$tag" "$repeats" "$mode" 2>&1 | tee "$tag.log" || rc=$?
printf '%s\n' "$rc" > "$tag.status"
if (( rc != 0 )); then exit "$rc"; fi
case "$mode" in
    custom)
        if (( repeats == 9 )); then python3 verify_device_route_model.py; fi
        ;;
    profile)
        python3 collect_current_paired_phases.py portable "traces/$tag.device.json" profile-phases.json
        python3 summarize_current_host_scopes.py "traces/$tag.device.json" > host-scopes.json
        ;;
esac
printf 'P800 replay result: %s/results/%s.json\n' "$PWD" "$tag"
