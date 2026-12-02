#!/usr/bin/env bash
set -euo pipefail
root=$(pwd -P)
build="$root/c8-tail-score-build-v1"
replay="$root/c8-tail-score-replay-v1"
if bash "$build/input/run-build.sh" "$root" "$build" > "$build/driver.log" 2>&1; then
    printf '0\n' > "$build/driver.status"
else
    status=$?
    printf '%s\n' "$status" > "$build/driver.status"
    exit "$status"
fi
if bash "$replay/input/run-replay.sh" "$root" > "$replay/driver.log" 2>&1; then
    printf '0\n' > "$replay/driver.status"
else
    status=$?
    printf '%s\n' "$status" > "$replay/driver.status"
    exit "$status"
fi
