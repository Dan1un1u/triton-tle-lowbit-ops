#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../../benchmarks/kunlun_p800/runtime.sh"
trial=$(realpath -e "$1")
mkdir "$2"
dst=$(realpath -e "$2")
stem=p800_history_640_depth3
p800_verify_environment
docker run --rm --pull=never --network none \
    -v "$trial:/probe:ro" -v "$dst:/evidence:rw" -v "$P800_FLAGTREE_DIR:/flagtree:ro" -w /probe \
    --entrypoint /bin/bash "$P800_IMAGE" -c '
    set -euo pipefail
    x=/flagtree/triton/backends/xpu/xpu3/bin
    export LD_LIBRARY_PATH=/flagtree/triton/backends/_xtdk_llvm19/lib:${LD_LIBRARY_PATH:-}
    "$x/clang" --version > /evidence/version
    args=(--xpu-arch=xpu3 --xpu-device-only -x xpu -DCDNN_Inst_Is_Used -O2 "$1.xpu")
    "$x/clang" "${args[@]}" -S -o /evidence/matched.s
    "$x/clang" "${args[@]}" -c -o /evidence/matched.o
    "$x/xpu3-elfconv-triton" /evidence/matched.o /evidence/matched.xpubin "$x"
    ' audit "$stem"
cmp "$trial/long_variant/$stem.xpubin" "$dst/matched.xpubin"
python3 -B - "$dst" "$trial" <<'PY'
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

root, trial = map(Path, sys.argv[1:])
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
asm = (root / "matched.s").read_text()
modes = Counter()
for line in asm.splitlines():
    inst = line.partition("#")[0].strip()
    if inst and inst.split()[0] in ("mm", "mm_acc"):
        modes[inst.split()[0]+"("+inst.rsplit(",", 1)[1].strip()+")"] += 1
assert all(modes[m] for m in ("mm(44)", "mm(5)", "mm_acc(12)", "mm_acc(5)"))
proof = json.loads((trial / "k640-build.json").read_bytes())
assert proof["binary"] == digest(root/"matched.xpubin")
result = dict(compiler=(root/"version").read_text().splitlines()[0], matrix_modes=modes,
              source=digest(trial/"p800_history_640_depth3.xpu"), xpubin=proof["binary"],
              xpu_object_matches=True, assembly=digest(root/"matched.s"))
(root/"assembly.json").write_text(json.dumps(result, indent=2)+"\n")
print(modes)
PY
