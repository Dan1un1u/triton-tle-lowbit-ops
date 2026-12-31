#!/usr/bin/env bash
# Separate same-card groups. Never pass auxiliary trials to the speed report.
set -euo pipefail
umask 077
u=$(cd "$(dirname "$0")" && pwd)
b=$(realpath "$u/../../benchmarks/kunlun_p800")
root=$(realpath -e "$1")
slot=$2
index=$3
case "$slot" in
    a1|a2) arms=(P V Q G I L S W); ids=() ;;
    aw) arms=(h H A k K B); ids=() ;;
    *) exit 2 ;;
esac
if [[ "$slot" == a1 || "$slot" == a2 ]]; then
    ids=(--ids "$u/subset${slot#a}.json")
fi
target="$root/$slot"
mkdir "$target"
export P800_TIMEOUT_SECONDS=22000
primary=$P800_UUID
bind_aux() {
    local assignment
    assignment=$(python3 -B "$u/accuracy_device.py" "$index")
    eval "$assignment"
    test -n "$P800_UUID"
    test "$primary" != "$P800_UUID"
    if [[ -n "$expected" ]]; then test "$expected" = "$P800_UUID"; fi
    expected=$P800_UUID
    source "$b/device.sh"
}
expected=
bind_aux
echo STEP-prepare-"$slot"
bash "$b/replay.sh" prepare "$target/anchor" >"$target/build.log" 2>&1
# Timings from this mandatory device check are excluded from all speed claims.
bash "$b/tail.sh" timing "$target/anchor" >"$target/check.log" 2>&1
echo STEP-verified-"$slot"
paths=()
for arm in "${arms[@]}"; do
    bind_aux
    case "$arm" in
        A) src="$root/bf16" ;;
        h|k|H|K|B) src="$root/w8a8" ;;
        *) src="$target/anchor" ;;
    esac
    echo STEP-"$slot$arm"
    bash "$u/run.sh" "$src" "$target/$slot$arm" "$root/diag" "$arm" "${ids[@]}" \
        --preheat "$root/diag" >"$target/$slot$arm.log" 2>&1
    paths+=("$target/$slot$arm")
    echo STEP-done-"$slot$arm"
done
python3 -B "$u/export.py" "$target/export" "$target/anchor" "${paths[@]}"
