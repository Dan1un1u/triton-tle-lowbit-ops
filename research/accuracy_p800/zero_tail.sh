#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
b=$(realpath "$here/../../benchmarks/kunlun_p800")
src=$(realpath -e "$1")
dst=$(realpath -m "$2")
test ! -e "$dst"
mkdir "$dst"
# Copy the verified build, never copy previous measurement or timing files.
(cd "$src" && python3 -B "$b/check_attention.py" before-model)
python3 -B - "$here" "$b" "$src" "$dst" <<'PY'
from pathlib import Path
import shutil
import sys
here, b, src, dst = map(Path, sys.argv[1:])
shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(
    "p800_history_640_depth3.json", "boundary-*.json", "*.log", "*.log.*",
    "results", "cache", "traces", "__pycache__"))
for name in ("results", "cache", "traces"):
    (dst / name).mkdir()
shutil.copyfile(here/"zero_tail.py", dst/"zero_tail.py")
lines = (b/"tail.sh").read_text().splitlines()
assert sum(line.startswith("here=") for line in lines) == 1
lines = ['here="${BENCH:?}"' if line.startswith("here=") else line for line in lines]
script = "\n".join(lines) + "\n"
assert script.count('python -u "$@"') == 2
(dst / "run-zero.sh").write_text(script.replace('python -u "$@"', 'python -u zero_tail.py "$@"'))
PY
export BENCH="$b"
bash "$dst/run-zero.sh" timing "$dst"
bash "$dst/run-zero.sh" boundary "$dst"
