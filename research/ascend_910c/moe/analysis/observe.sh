#!/usr/bin/env bash
# Host-only CLI. Read the selected build and the packaged observer without
# replacing any member of the executable candidate.
set -euo pipefail
umask 077
if (( $#<2 )); then
    echo 'observe.sh FRESH_PREFIX [all run_moe.sh flags]' >&2
    exit 2
fi
: "${M:?source study_env.sh}" "${BOARD:?select an idle physical board}"
[[ -f "$M/board_sample.py" && -f "$M/run_moe.sh" && -f "$M/sources.json" ]]
if [[ ! "$1" =~ ^(.*/)?[a-zA-Z0-9][-a-zA-Z0-9_]*$ ]]; then
    echo 'use a simple name within your private run directory' >&2; exit 2
fi
prefix=$(realpath -m "$1")
shift
[[ -d "$(dirname "$prefix")" ]]
for suffix in .run.log .log .rc .path .json -board.json -observer.log;do
    if [[ -e "$prefix$suffix" || -L "$prefix$suffix" ]]; then
        echo "occupied output: $prefix$suffix" >&2
        exit 2
    fi
done
set -o noclobber
: >"$prefix.log"
python3 -B "$M/board_sample.py" "$prefix.run.log" "$prefix.rc" "$BOARD" \
    --interval 15 --limit 5400 >"$prefix-board.json" 2>"$prefix-observer.log" &
observer=$!
trap 'rc=$?; if [[ ! -e "$prefix.rc" ]];then echo "$rc" >"$prefix.rc";fi; wait "$observer" || :' EXIT
result=0
bash "$M/run_moe.sh" "$@" 2>>"$prefix.log" | tee "$prefix.run.log" | \
    sed -un 's/^STAGED //p' >"$prefix.path" || result=$?
echo "$result" >"$prefix.rc"
wait "$observer"
trap - EXIT
if ((result)); then
    echo "stage failed. See $prefix.log and $prefix.run.log" >&2
    exit "$result"
fi
python3 -B - "$prefix" "$BOARD" <<'PY'
from pathlib import Path
import json,sys
prefix,board=sys.argv[1:]
raw,=Path(prefix+".path").read_text().splitlines()
root=Path(raw)
check=json.loads(Path(prefix+"-board.json").read_bytes())
if not (root.is_absolute() and check["board"]==int(board) and check["completed"] and
        check["dual_present"]>0 and check["conflict"]==check["uncertain"]==0):
    raise SystemExit("board observation incomplete or conflicting. Do not use this pair.")
source=root/"c8-decode-host-compat-v2"/"moe-verified.json"
body=source.read_bytes()
meta=json.loads(body)
if meta["board"]!=int(board) or meta["devices"]!=[2*int(board),2*int(board)+1]:
    raise SystemExit("witness differs from sampled physical board")
with open(prefix+".json","xb") as output:
    output.write(body)
print(source)
PY
