#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
output=$(realpath -- "$2")
project=/data/flagos-qwen3-int8-2507
test -f "$project/.flagos-qwen3-int8"
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
[[ "$output" == "$root"/c8-paged-int8-pv-replay-* ]]
prior="$root/c8-tail-score-replay-v1"
build=$(cat "$output/input/build-stage")
[[ "$build" =~ ^c8-paged-int8-pv-build-v[0-9]+$ ]]
test "$(cat "$prior/driver.status")" = 0
test "$(cat "$root/$build/driver.status")" = 0
(cd "$root/$build" && sha256sum --strict --quiet -c result-sha256.txt)
cp "$prior/input/"*.py "$output/input/"

python3 - "$prior/input/run-replay.sh" "$output/input/run-replay.sh" "$(basename "$output")" "$build" <<'PY'
from pathlib import Path
import sys

source, destination, name, build = sys.argv[1:]
text = Path(source).read_text()
edits = {
    "name=c8-tail-score-replay-v1\n": f"name={name}\n",
    'schedule="$root/c8-tail-score-build-v1"': f'schedule="$root/{build}"',
    "timeout --kill-after=15s 240s docker run": "timeout --kill-after=15s 330s docker run",
    "/variant/c8_tail_score_experiment.py bench": "/variant/bench_c8_paged_int8_pv.py",
}
for before, after in edits.items():
    assert text.count(before) == 1, before
    text = text.replace(before, after)
Path(destination).write_text(text)
PY
bash -n "$output/input/run-replay.sh"
bash "$output/input/run-replay.sh" "$root"
