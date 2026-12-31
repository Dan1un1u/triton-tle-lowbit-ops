#!/usr/bin/env bash
# Read-only reuse of the existing NZ build, only compile the new AIV restore.
set -euo pipefail
umask 077
here=$(dirname "$(realpath -e "$0")")
joint=$(realpath -e "$1")
mkdir "$2"
dest=$(realpath -e "$2")
bash "$here/build_vector.sh" "$dest/new" moe_reclaim
cp -r "$joint/direct/nz-bulk" "$dest/base"
cp "$joint/next/objects/"{moe_expand,moe_fold,moe_restore}.o "$dest/"
cp "$dest/new/moe_reclaim.o" "$dest/"
python3 -B - "$dest" "$here" "$joint" <<'PY'
import hashlib,json,sys
from pathlib import Path
dest,src,prod=map(Path,sys.argv[1:])
spec=json.loads((dest/"base/index.json").read_bytes())
def pin(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
for k,v in spec["files"].items():
    if pin(dest/"base"/k)!=v:
        raise ValueError(k)
prior=json.loads((prod/"next/sources.json").read_bytes())
for name in ("moe_expand.cce","moe_fold.cce","moe_restore.cce"):
    if pin(src/name)!=prior["files"][name]:
        raise ValueError(name+" changed, rebuild the object")
before={file:h for h,file in (line.split() for line in
        (prod/"next/objects/objects.sha256").read_text().splitlines())}
for name in ("moe_expand.o","moe_fold.o","moe_restore.o"):
    if pin(dest/name)!=before[name]:
        raise ValueError(name+" changed")
if pin(dest/"moe_reclaim.o")!=pin(dest/"new/moe_reclaim.o"):
    raise ValueError("wrong restore")
PY
(cd "$dest";sha256sum *.o > objects.sha256)
