#!/usr/bin/env bash
# Read-only input from a prepared trial, separate diagnostic, not an acceptance run.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
b=$(realpath -e "$1/benchmarks/kunlun_p800")
src=$(realpath -e "$2")
out=$(realpath -m "$3")
test ! -e "$out"
(cd "$src" && python3 -B "$b/check_attention.py" before-model)
python3 -B - "$here" "$b" "$src" "$out" <<'PY'
from pathlib import Path
import shutil, sys
here, b, src, out = map(Path, sys.argv[1:])
shutil.copytree(src,out,ignore=shutil.ignore_patterns(
    "*.log","*.log.*","boundary-*.json","cache","results","traces","__pycache__"))
for name in ("results","traces","cache"):
    (out/name).mkdir()
shutil.copyfile(here/"capture_early.py",out/"capture_early.py")
text = (b/"tail.sh").read_text()
start = [line for line in text.splitlines() if line.startswith("here=")]
assert len(start)==1 and text.count("args=(attention_boundary.py --verify)")==1
text = text.replace(start[0],'here="$BENCH"')
text = text.replace("args=(attention_boundary.py --verify)","args=(capture_early.py)")
(out/"probe.sh").write_text(text)
PY
BENCH="$b" bash "$out/probe.sh" boundary "$out"
