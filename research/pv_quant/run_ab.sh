#!/usr/bin/env bash
set -euo pipefail
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
export FLAGOS_T150_DEVICES=${FLAGOS_T150_DEVICES:-0,1}
export FLAGOS_T150_OVERLAY="$root/baselines/qwen3-30b-tiangai150-20261204/overlay/site"
export FLAGOS_T150_BENCH_DATA=$PWD/repo/backends/tiangai150/baselines/qwen3-30b-20261204
src="$PWD/repo"
parent=${PV_REPO:-$root/attention-handoff-verifytiangai1501797339615779/repo}
mkdir "$src"
git -C "$parent" archive 3a9fe8294e7a8cf4093a332083e8f65a12136090 | tar -xC "$src"
arms=${1:-frozen,full_even}
pairs=${2:-6}
IFS=, read -r -a variants <<< "$arms"
count=${#variants[@]}
[[ "$pairs" =~ ^[1-9][0-9]*$ && "$count" -ge 2 ]]
cp pv_policy.py online.py short.py schedule.py pv_runtime.py head.py screen.py "$src/qwen3_int8/"
if [[ "$arms" == *full_ak* || "$arms" == *full_av* || "$arms" == *full_direct* || "$arms" == *full_center* ]]; then
    : "${PV_TABLES:?Supply the original 910C calibration directory}"
    cp kv_910.py kv_shadow.py "$src/qwen3_int8/"
    for pair in keyScale1/dev_k.json vcal1/dev_scale.json; do
        mkdir -p "$src/qwen3_int8/$(dirname "$pair")"
        cp "$PV_TABLES/$pair" "$src/qwen3_int8/$pair"
    done
fi
python3 inject_ab.py "$arms"
if [[ "$arms" == *full_direct* || "$arms" == *full_center* ]]; then
    [[ "${PV_BOTH_PHASES:-0}" == 0 && "$arms" != *full_ak* && "$arms" != *full_av* ]]
    cp direct_v.py "$src/qwen3_int8/"
    python3 -c "from inject_direct import inject; inject('repo/qwen3_int8')"
elif [[ "${PV_BOTH_PHASES:-0}" == 1 ]]; then
    cp kv_decode.py "$src/qwen3_int8/"
    python3 -c "from inject_kv_decode import inject; inject('repo/qwen3_int8')"
fi
if [[ -n ${PV_LIVE_ARMS:-} ]]; then
    [[ ${PV_DIAGNOSTIC:-0} == 1 ]]
    cp capture_pv.py "$src/qwen3_int8/"
    python3 - "$arms" "$PV_LIVE_ARMS" <<'PY'
from pathlib import Path
import sys,re
choices=set(sys.argv[1].split(","))
live=tuple(sys.argv[2].split(","))
assert set(live)<=choices and all(re.fullmatch(r"full_[a-z0-9]+",v)for v in live)
file=Path("repo/qwen3_int8/pv_runtime.py")
src=file.read_text()
assert src.count("LIVE_ARMS = ()")==1
file.write_text(src.replace("LIVE_ARMS = ()",f"LIVE_ARMS = {live!r}"))
PY
fi
if [[ ${PV_RECALL:-0} == 1 ]]; then
    cp recall.py "$src/qwen3_int8/"
    python3 -c "from recall import inject; inject('repo/qwen3_int8', False)"
elif [[ ${PV_DIAGNOSTIC:-0} == 1 ]]; then
    [[ "$pairs" == 3 || "$pairs" == 4 || "$pairs" == 8 || "$pairs" == 24 ]]
    cp quality.py holdout.py "$src/qwen3_int8/"
    python3 -c "from quality import inject; inject('repo/qwen3_int8', $pairs == 4,extra=$pairs == 8,code=$pairs == 24)"
    if [[ -n ${PV_TEACHER_DIR:-} ]]; then
        [[ ( "$pairs" == 4 || "$pairs" == 8 || "$pairs" == 24 ) && -f "$PV_TEACHER_DIR/teacher-$((pairs-1)).pt" ]]
        export PV_TEACHER_DIR
        python3 - <<'PY'
import pathlib
path=pathlib.Path("repo/qwen3_int8/run_t150_portable.sh")
s=path.read_text()
key='--mount type=bind,src="$out",dst=/reports'
assert s.count(key)==1
path.write_text(s.replace(key,'--mount "type=bind,src=$PV_TEACHER_DIR,dst=/teacher,readonly" '+key))
PY
    fi
elif [[ -n ${PV_TEACHER_DIR:-} ]]; then
    echo "A teacher may be used only in an untimed diagnostic." >&2
    exit 1
fi
export USE_FLAGGEMS=0 FLAGOS_PROFILE_PORTABLE=1 FLAGOS_PROFILE_QUANT=1 FLAGOS_PREFILL_RECORD_GUARD=1
export FLAGOS_T150_PREFILL_TILE=256x128 FLAGOS_T150_SPECIALIZED_PREFILL=1 FLAGOS_T150_SPECIALIZED_DECODE=1
export FLAGOS_T150_SPECIALIZED_MOE=1 FLAGOS_T150_TRANSPOSED_V=1
tag=$(basename "$PWD"|tr '[:upper:]' '[:lower:]')-ab
echo "$tag"
test ! -e "$root/reports/$tag"
bash "$src/qwen3_int8/run_t150_portable.sh" "$src" "$tag" bench --warmup "$count" --repeats "$((count*pairs))"
job=flagos-t150-$tag
rc=$(docker wait "$job")
docker logs "$job" >ab.log 2>&1
docker rm "$job" >/dev/null
if [ "$rc" != 0 ]; then
  grep -E 'Error|Exception|/work/.+py|Assertion|Traceback' ab.log|tail -18|cut -c1-250 || true
  exit 1
fi
python3 - "$root/reports/$tag" <<'PY'
import sys,json,pathlib
p=pathlib.Path(sys.argv[1])
r=json.loads((p/'requests.json').read_text())
assert r['completed'] and r['effective_graph']=='FULL_DECODE_ONLY'
for row in r['samples']:
    assert sorted(w["rank"] for w in row["workers"])==[0,1]
    for x in row['workers']:
        assert x["graph_replays"]==127
        assert x["pv_trial"]["arm"]==row['arm']
        if row["arm"] not in ("frozen","repeat"):
            keys=("16384","24576","32768") if row["arm"].startswith("from16_") else ("24576","32768")
            if row['arm'].startswith('full_'): keys=('8192','16384','24576','32768')
            assert x["pv_trial"]["calls"]==dict.fromkeys(keys,48)
            need = dict.fromkeys(keys,48)
            assert x["pv_trial"]["verified_layer_names"]==need
            assert {k:v for k,v in need.items() if v} == {k:c["calls"] for k,c in x["prefill_domain_guard"].items()}
        assert all(c["rerun_tiles"]==0 and c["tiles"]==256*c["calls"] for c in x["prefill_domain_guard"].values())
import os
for arm in filter(None,os.getenv("PV_LIVE_ARMS","").split(",")):
    assert len(list((p/arm[len("full_"):]).glob("pv-*.pt")))==384
print(json.dumps(r))
PY
