#!/usr/bin/env bash
set -euo pipefail
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
export FLAGOS_T150_DEVICES=${FLAGOS_T150_DEVICES:-0,1}
export FLAGOS_T150_OVERLAY="$root/baselines/qwen3-30b-tiangai150-20261204/overlay/site"
export FLAGOS_T150_BENCH_DATA=$PWD/repo/backends/tiangai150/baselines/qwen3-30b-20261204
src="$PWD/repo"
parent=${PV_REPO:-$root/attention-handoff-verifytiangai1501797339615779/repo}
[[ ${PV_PROMPT:-benchmark} == benchmark || ${PV_PROMPT:-benchmark} == records || ${PV_PROMPT:-benchmark} == sql || ${PV_PROMPT:-benchmark} == source || ${PV_PROMPT:-benchmark} == articles ]]
mkdir "$src"
git -C "$parent" archive 3a9fe8294e7a8cf4093a332083e8f65a12136090 | tar -xC "$src"
python3 - <<'PY'
from pathlib import Path
import os
file=Path('repo/qwen3_int8/vllm_t150_portable.py')
text=file.read_text()
mark='                    _specialized_prefill_counts[max_context] += 1'
assert text.count(mark)==1
text=text.replace(mark,'''                    if max_context in (24576,32768):
                        from qwen3_int8.capture_pv import capture
                        capture(grouped_query,k_cache,v_cache,meta.block_table,max_context,
                                _specialized_prefill_counts[max_context],self.scale,output[:n])
'''+mark)
if os.getenv('PV_ALL_CHUNKS')=='1':
    assert os.getenv("PV_ONLY16")!="1" and os.getenv("PV_ONLY8")!="1"
    assert text.count("if max_context in (24576,32768):")==1
    text=text.replace("if max_context in (24576,32768):","if max_context in (8192,16384,24576,32768):")
elif os.getenv('PV_ONLY16')=='1' or os.getenv('PV_ONLY8')=='1':
    assert not (os.getenv('PV_ONLY16')=='1' and os.getenv('PV_ONLY8')=='1')
    context=8192 if os.getenv('PV_ONLY8')=='1' else 16384
    assert text.count('if max_context in (24576,32768):')==1
    text=text.replace('if max_context in (24576,32768):',f'if max_context == {context}:')
file.write_text(text)
PY
cp capture_pv.py "$src/qwen3_int8/"
if [[ ${PV_CAPTURE_FULL:-0} == 1 ]]; then
  grep -Fq 'if layer in (0, 8, 16, 24, 32, 40, 47):' "$src/qwen3_int8/capture_pv.py"
  sed -i 's/if layer in (0, 8, 16, 24, 32, 40, 47):/if 0 <= layer < 48:/' "$src/qwen3_int8/capture_pv.py"
fi
if [[ ${PV_PROMPT:-benchmark} != benchmark ]]; then
  cp holdout.py quality.py "$src/qwen3_int8/"
  if [[ "$PV_PROMPT" == articles ]]; then
    cp "$PV_ARTICLE" "$src/long-context.txt"
  fi
  export PV_PROMPT
  python3 - <<'PY'
from pathlib import Path
import os
path = Path("repo/qwen3_int8/bench_vllm_graph_32k.py")
src = path.read_text()
# Verify the original fixed trajectory, then select the held-out input.
mark = "    ids, output = workload(args.trajectory)"
assert src.count(mark) == 1
prompt=os.environ['PV_PROMPT']
if prompt=="articles":
    src=src.replace(mark,mark+"""
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('/models/int8/tokenizer.json')
    text=Path('/work/long-context.txt').read_text(encoding='utf8')
    seq=tok.encode(text,add_special_tokens=False).ids
    assert len(seq)>32768
    ids=seq[:16384]+seq[-16384:]
    assert token_hash(ids)=='4f1c0f5efdb95ad57c0fd54b853bf18b025d175384b81ef742b921714bb4511f'""")
elif prompt=='records':
    src = src.replace(mark, mark + """
    from qwen3_int8.holdout import tokens
    ids = tokens()""")
elif prompt=="source":
    src=src.replace(mark, mark+"""
    from qwen3_int8.holdout import source_tokens
    ids = source_tokens()""")
else:
    assert prompt == "sql"
    src = src.replace(mark, mark + """
    from qwen3_int8.quality import workloads
    ids = dict(workloads(ids))["sql"]""")
src = src.replace("input_token_sha256=INPUT_HASH", f"input_token_sha256=token_hash(ids), prompt={prompt!r}")
path.write_text(src)
PY
fi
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
if [ "$rc" = 0 ]; then docker rm "$job" >/dev/null; fi
tail -c 500 capture.log
test "$rc" = 0
python3 - "$root/reports/$tag" <<'PY'
import sys,json,pathlib,os
p=pathlib.Path(sys.argv[1])
r=json.loads((p/'requests.json').read_text())
assert r['completed'] and r['effective_graph']=='FULL_DECODE_ONLY'
assert all(x['graph_replays']==127 for row in r['samples'] for x in row['workers'])
assert len(list(p.glob('pv-*.pt')))==(384 if os.getenv("PV_ALL_CHUNKS")=="1" else 96 if os.getenv("PV_ONLY16")=="1" or os.getenv("PV_ONLY8")=="1" else 192)
print(r['median'],r['input_token_sha256'])
PY
