#!/usr/bin/env bash
# Stage an isolated routed-layout trial; compile row and tiled Down with the
# same generator and compare actual programs with the simulated input files.
set -euo pipefail
umask 077
here=$(dirname "$(realpath -e "$0")")
base=$(realpath -e "$1")
fusion=$(realpath -e "$2")
prod=$(realpath -e "$3")
probe=$(realpath -e "$4")
row=$(realpath -e "$5")
tiled=$(realpath -e "$6")
mkdir "$7"
out=$(realpath -e "$7")
shift 7
cp "$prod/next/objects/"{moe_activation,moe_expand,moe_fold}.o "$out/"
cp "$probe/blocked.o" "$out/"
python3 -B "$here/blocked.py" "$out/blocked.cce"
cmp "$out/blocked.cce" "$probe/blocked.cce"
(cd "$out";sha256sum *.o > objects.sha256)
python3 -B - "$probe/summary.json" "$out" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
s=json.loads(Path(sys.argv[1]).read_bytes())
assert set(s)=={"step","pairs","shuffle","skew256"}
for k,r in s.items():
    p=Path(sys.argv[2])/("moe_activation.o" if k=="skew256" else "blocked.o")
    if (r["sha256"]!=sha256(p.read_bytes()).hexdigest() or r["output"]!=s["skew256"]["output"]
        or any(r[q] for q in ("changed_q","changed_s","overflow","holes"))):
        raise ValueError("failed producer simulation "+k)
PY
for name in "$@";do
    d="$row"
    opts=()
    case "$name" in
        base) ;;
        whole|wholekeep|keep|panel|panelkeep) opts=(--load-mode "$name") ;;
        tiles|tileskeep) d=$tiled; opts=(--load-mode "$name") ;;
        *) exit 12 ;;
    esac
    bash "$here/build_columns.sh" "$base" "$fusion" "$out/$name" 512 --piped-store \
        --bundle 16 --pair-tile reuse --weight-layout nz-bulk "${opts[@]}"
    for f in col.mlir nz.bc scaled.bc scaled.o restore.o;do
        cmp "$d/$name/w512/$f" "$out/$name/w512/$f"
    done
done
cmp "$prod/direct/nz-bulk/w512/scaled.o" "$out/base/w512/scaled.o"
