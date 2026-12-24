#!/usr/bin/env bash
# Run the non-portable ixFormer W8A8 binding on new natural retrieval requests.
set -euo pipefail
umask 077
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
export FLAGOS_T150_OVERLAY="$root/baselines/qwen3-30b-tiangai150-20261204/overlay/site"
: "${PV_REPO:?}" "${FLAGOS_T150_DEVICES:?}" "${PV_RECALL_SUITE:?}"
[[ $PV_RECALL_SUITE =~ ^(7|8|time)$ ]]
[[ $FLAGOS_T150_DEVICES =~ ^([0-9]+),([0-9]+)$ ]]
((BASH_REMATCH[1]%2==0 && BASH_REMATCH[1]+1==BASH_REMATCH[2]))
job=$(mktemp -d "$root/reports/pvnative-XXXXXXXX")
cp recall.py "$job/"
cd "$job"
mkdir repo
git -C "$PV_REPO" archive 3a9fe8294e7a8cf4093a332083e8f65a12136090 | tar -xC repo
export FLAGOS_T150_BENCH_DATA=$PWD/repo/backends/tiangai150/baselines/qwen3-30b-20261204
if [[ $PV_RECALL_SUITE == time ]]; then
    repeats=8
else
    repeats=32
    cp recall.py repo/qwen3_int8/
    python3 -c "from recall import inject; inject('repo/qwen3_int8',True)"
fi
unset USE_FLAGGEMS FLAGOS_T150_FLOAT_MOE FLAGOS_T150_SPECIALIZED_PREFILL FLAGOS_T150_SPECIALIZED_DECODE FLAGOS_T150_SPECIALIZED_MOE
export FLAGOS_PROFILE_PORTABLE=0 FLAGOS_PROFILE_QUANT=1 FLAGOS_T150_ATTENTION=prefill-decode
tag=$(basename "$job"|tr '[:upper:]' '[:lower:]')-w8
echo RUN_DIR="$job" DATA_DIR="$root/reports/$tag"
bash repo/qwen3_int8/run_t150_portable.sh "$PWD/repo" "$tag" bench --warmup 1 --repeats "$repeats"
name=flagos-t150-$tag
rc=$(docker wait "$name")
docker logs "$name" >native.log 2>&1
docker rm "$name" >/dev/null
if [[ $rc != 0 ]]; then tail -12 native.log|cut -c1-180;exit 1;fi
echo NATIVE_DONE
