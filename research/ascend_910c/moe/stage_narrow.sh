#!/usr/bin/env bash
# Compile the additional single-panel shape on CPU. Keep the baseline
# W512 *and* the front16 objects unchanged and compare them byte for byte.
set -euo pipefail
umask 077
here=$(dirname "$(realpath -e "$0")")
source "$here/study_env.sh"
joint=$(realpath -e "$1")
mkdir "$2"
dest=$(realpath -e "$2")
mode=${3:-row}
args=()
case "$mode" in
    row) ref="$joint/direct/nz-bulk" ;;
    tileskeep) ref="$joint/tileskeep"; args+=(--load-mode tileskeep) ;;
    *) exit 2 ;;
esac
bash "$M/build_columns.sh" "$HF" "$A" "$dest/base" 256 512 --piped-store \
    --bundle 16 --pair-tile reuse --weight-layout nz-bulk "${args[@]}"
for f in restore.o scaled.o col.mlir scaled.bc nz.bc;do
    cmp "$dest/base/w512/$f" "$ref/w512/$f"
done
for f in moe_reclaim moe_fold moe_expand moe_restore;do
    cp "$joint/next/objects/$f.o" "$dest/"
done
python3 -B - "$M" "$dest" "$joint" <<'PY'
from pathlib import Path
import hashlib,sys,json
m,d,j=map(Path,sys.argv[1:])
old=json.loads((j/"next/sources.json").read_bytes())["files"]
pins={k:v for v,k in (s.split() for s in (j/"next/objects/objects.sha256").read_text().splitlines())}
for obj in d.glob("*.o"):
    dep=obj.with_suffix(".cce").name
    assert hashlib.sha256((m/dep).read_bytes()).hexdigest()==old[dep],dep
    assert hashlib.sha256(obj.read_bytes()).hexdigest()==pins[obj.name],obj.name
PY
(cd "$dest"; sha256sum *.o > objects.sha256)
echo VERIFIED_W512
