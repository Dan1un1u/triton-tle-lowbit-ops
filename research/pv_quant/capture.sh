#!/usr/bin/env bash
set -euo pipefail
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
export FLAGOS_T150_DEVICES=${FLAGOS_T150_DEVICES:-0,1}
export FLAGOS_T150_OVERLAY="$root/baselines/qwen3-30b-tiangai150-20261204/overlay/site"
export FLAGOS_T150_BENCH_DATA=$PWD/repo/backends/tiangai150/baselines/qwen3-30b-20261204
src="$PWD/repo"
parent="$root/attention-handoff-verifytiangai1501797339615779/repo"
mkdir "$src"
git -C "$parent" archive 3a9fe8294e7a8cf4093a332083e8f65a12136090 | tar -xC "$src"
python3 - <<'PY'
from pathlib import Path
file=Path('repo/qwen3_int8/vllm_t150_portable.py')
text=file.read_text()
mark='                    _specialized_prefill_counts[max_context] += 1'
assert text.count(mark)==1
text=text.replace(mark,'''                    if max_context in (24576,32768):
                        from qwen3_int8.capture_pv import capture
                        capture(grouped_query,k_cache,v_cache,meta.block_table,max_context,
                                _specialized_prefill_counts[max_context],self.scale,output[:n])
'''+mark)
file.write_text(text)
PY
cp capture_pv.py "$src/qwen3_int8/"
export USE_FLAGGEMS=0 FLAGOS_PROFILE_PORTABLE=1 FLAGOS_PROFILE_QUANT=1 FLAGOS_PREFILL_RECORD_GUARD=1
export FLAGOS_T150_PREFILL_TILE=256x128 FLAGOS_T150_SPECIALIZED_PREFILL=1 FLAGOS_T150_SPECIALIZED_DECODE=1
export FLAGOS_T150_SPECIALIZED_MOE=1 FLAGOS_T150_TRANSPOSED_V=1
tag=$(basename "$PWD"|tr '[:upper:]' '[:lower:]')-capture
echo "$tag"
test ! -e "$root/reports/$tag"
bash "$src/qwen3_int8/run_t150_portable.sh" "$src" "$tag" bench --warmup 1 --repeats 2
job=flagos-t150-$tag
rc=$(docker wait "$job")
docker logs "$job" >capture.log 2>&1
tail -c 500 capture.log
test "$rc" = 0
python3 - "$root/reports/$tag" <<'PY'
import sys,json,pathlib
p=pathlib.Path(sys.argv[1])
r=json.loads((p/'requests.json').read_text())
assert r['completed'] and r['effective_graph']=='FULL_DECODE_ONLY'
assert all(x['graph_replays']==127 for row in r['samples'] for x in row['workers'])
assert len(list(p.glob('pv-*.pt')))==192
print(r['median'],r['input_token_sha256'])
PY
