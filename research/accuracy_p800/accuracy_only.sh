#!/usr/bin/env bash
# One optional auxiliary board per call. Timings are never part of acceptance.
set -euo pipefail
umask 077
u=$(cd "$(dirname "$0")" && pwd)
b=$(realpath "$u/../../benchmarks/kunlun_p800")
root=$(realpath -e "$1")
slot=$2
index=$3
completed_root=''
if [[ $# == 4 ]]; then completed_root=$(realpath -e "$4"); fi
python3 -B "$u/dev_panel.py"
case "$slot" in
    a1) arms=(P V Q G I L S W); ids=("$u/dev24a.json") ;;
    a2) arms=(P V Q G I L S W); ids=("$u/dev24b.json") ;;
    aw) arms=(h H A k K B); ids=("$u/dev48.json") ;;
    *) exit 2 ;;
esac
mkdir -p "$root/light"
target="$root/light/$slot"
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
if [[ -z "$completed_root" ]]; then
    bash "$b/replay.sh" prepare "$target/anchor" >"$target/build.log" 2>&1
    bash "$b/tail.sh" timing "$target/anchor" >"$target/check.log" 2>&1
else
    # Existing full controls can be subsampled only with matching device,
    # dataset and passed launch checks. No partial runs are imported.
    python3 -B - "$u" "$completed_root/$slot" "$target" "$slot" "$root/diag" <<'PY'
import os,sys
from pathlib import Path
from hashlib import sha256
sys.path.insert(0,sys.argv[1])
from auxiliary_cards import check,load
from dev_panel import ids
prior,out,slot,panel=Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],Path(sys.argv[5])
assert check(prior/"anchor")==os.environ["P800_UUID"]
(out/"anchor").symlink_to(prior/"anchor",target_is_directory=True)
for arm in ("hH" if slot=="aw" else "PVQ"):
    name=slot+arm
    doc=load(prior/name/"results/study.json")
    cfg=doc["config"]
    assert doc["completed"] and doc["device_uuid"]==os.environ["P800_UUID"]
    assert cfg["dataset"]==sha256((panel/"manifest.json").read_bytes()).hexdigest()
    assert cfg["arms"]==arm and set(ids(slot))<=set(cfg["indices"])
    assert len(doc["samples"])==len(cfg["indices"]) and not (cfg["repeat"] or cfg["rotate"])
    assert (prior/(name+".log")).is_file()
    (out/name).symlink_to(prior/name,target_is_directory=True)
    (out/(name+".log")).symlink_to(prior/(name+".log"))
PY
fi
echo STEP-verified-"$slot"
paths=()
for arm in "${arms[@]}"; do
    if [[ -L "$target/$slot$arm" ]]; then
        paths+=("$target/$slot$arm")
        continue
    fi
    bind_aux
    case "$arm" in
        A) src="$root/bf16" ;;
        h|k|H|K|B) src="$root/w8a8" ;;
        *) src="$target/anchor" ;;
    esac
    echo STEP-"$slot$arm"
    bash "$u/run.sh" "$src" "$target/$slot$arm" "$root/diag" "$arm" --ids "${ids[0]}" \
        --preheat "$root/diag" >"$target/$slot$arm.log" 2>&1
    paths+=("$target/$slot$arm")
    echo STEP-done-"$slot$arm"
done
python3 -B "$u/export.py" "$target/export" "$target/anchor" "${paths[@]}"
