#!/usr/bin/env bash
# Standalone copy of just the BF16 arm in backends/tiangai150/tools/replay-32k.sh.
set -euo pipefail
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
export FLAGOS_T150_DEVICES=${FLAGOS_T150_DEVICES:-0,1}
export FLAGOS_T150_OVERLAY="$root/baselines/qwen3-30b-tiangai150-20261204/overlay/site"
export FLAGOS_T150_BENCH_DATA=$PWD/repo/backends/tiangai150/baselines/qwen3-30b-20261204
parent=${PV_REPO:-$root/attention-handoff-verifytiangai1501797339615779/repo}
mkdir repo profile
git -C "$parent" archive 3a9fe8294e7a8cf4093a332083e8f65a12136090 | tar -xC repo
tar -xzf "$FLAGOS_T150_BENCH_DATA/profiling-sources.tar.gz" -C profile bf16-prefill
unset USE_FLAGGEMS VLLM_FL_FLAGOS_BLACKLIST FLAGOS_PREFILL_SOFTMAX_TRIAL FLAGOS_PREFILL_GUARD_STRESS
unset FLAGOS_T150_SPECIALIZED_PREFILL FLAGOS_T150_SPECIALIZED_DECODE FLAGOS_T150_SPECIALIZED_MOE FLAGOS_T150_TRANSPOSED_V FLAGOS_T150_PREFILL_I8PV
export FLAGOS_PROFILE_PORTABLE=0 FLAGOS_PROFILE_QUANT=0 FLAGOS_T150_FLOAT_MOE=1 FLAGOS_T150_ATTENTION=prefill-decode
if [[ ${PV_RECALL:-0} == 1 ]]; then
    target=profile/bf16-prefill/qwen3_int8
    cp recall.py "$target/"
    python3 -c "from recall import inject; inject('$target', True)"
elif [[ ${PV_TEACHER_EXPORT:-0} == 1 ]]; then
    [[ ${1:-6} == 4 || ${1:-6} == 8 || ${1:-6} == 24 ]]
    target=profile/bf16-prefill/qwen3_int8
    cp quality.py holdout.py "$target/"
    mkdir "$target/source_fixture"
    cp repo/qwen3_int8/*.py "$target/source_fixture/"
    python3 -c "from quality import inject; inject('$target', with_source=$1 == 4, teacher=True, extra=$1 == 8, code=$1 == 24)"
    umask 077
fi
tag=$(basename "$PWD" | tr '[:upper:]' '[:lower:]')-bf16
echo "$tag"
test ! -e "$root/reports/$tag"
bash repo/qwen3_int8/run_t150_portable.sh "$PWD/profile/bf16-prefill" "$tag" float-profile --warmup 1 --repeats "${1:-6}"
job=flagos-t150-$tag
rc=$(docker wait "$job")
docker logs "$job" >bf16.log 2>&1
docker rm "$job" >/dev/null
if [ "$rc" != 0 ]; then tail -12 bf16.log |cut -c1-200; exit 1; fi
python3 - "$root/reports/$tag/requests.json" <<'PY'
import json,pathlib,sys
row=json.load(open(sys.argv[1]))
assert row['completed'] and row['arm']=='bf16' and row['effective_graph']=='FULL_DECODE_ONLY'
assert all(len(s['workers'])==2 and all(w['graph_replays']==127 for w in s['workers']) for s in row['samples'])
if "forced_tokens" in row:
    assert row["forced_tokens"]==0 and len(row["samples"])==(32 if row.get("recall_start") else 24)
elif row.get("diagnostic_only"):
    assert row["quality_reference"]=="bf16"
    assert all(y["workers"][0]["distances"]["top1_agree"]==128 for y in row["samples"])
    assert len(row["samples"]) in (4,8,24)
    for i in range(len(row["samples"])):
        (pathlib.Path(sys.argv[1]).parent/f"teacher-{i}.pt").chmod(0o600)
print(json.dumps(row))
PY
