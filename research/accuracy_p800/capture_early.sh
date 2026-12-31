#!/usr/bin/env bash
# Read-only input from a prepared trial, separate diagnostic, not an acceptance run.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
b=$(realpath -e "$1/benchmarks/kunlun_p800")
src=$(realpath -e "$2")
out=$(realpath -m "$3")
test "$#" == 3 || test "$#" == 4
test ! -e "$out"
(cd "$src" && python3 -B "$b/check_attention.py" before-model)
python3 -B - "$here" "$b" "$src" "$out" "${4:-}" <<'PY'
from pathlib import Path
import shutil, sys
here, b, src, out = map(Path, sys.argv[1:5])
shutil.copytree(src,out,ignore=shutil.ignore_patterns(
    "*.log","*.log.*","boundary-*.json","cache","results","traces","__pycache__"))
for name in ("results","traces","cache"):
    (out/name).mkdir()
program="capture_early.py"
if sys.argv[5]:
    import hashlib
    ref=Path(sys.argv[5])/"evaluation/stable_full.py"
    raw=(src/"compact_sparse_repair.py").read_bytes()
    assert raw.count(b"p.to(tl.bfloat16)")==2
    assert raw.replace(b"p.to(tl.bfloat16)",b"p.to(tl.float16)")==ref.read_bytes()
    assert hashlib.sha256(ref.read_bytes()).hexdigest()=="b53cfe838baa5ba7b332a1edf28e4f5a9a4f9b3a5f9e3be561c81dc08fe639c2"
    shutil.copyfile(ref,out/"stable_full.py")
    program="capture_stable.py"
shutil.copyfile(here/program,out/program)
text = (b/"tail.sh").read_text()
start = [line for line in text.splitlines() if line.startswith("here=")]
assert len(start)==1 and text.count("args=(attention_boundary.py --verify)")==1
text = text.replace(start[0],'here="$BENCH"')
text = text.replace("args=(attention_boundary.py --verify)",f"args=({program})")
(out/"probe.sh").write_text(text)
PY
BENCH="$b" bash "$out/probe.sh" boundary "$out"
