#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
root=${FLAGOS_T150_ROOT:-/data1/flagos-qwen3-tiangai150}
parent=${PV_REPO:-$root/attention-handoff-verifytiangai1501797339615779/repo}
export FLAGOS_T150_OVERLAY="$root/baselines/qwen3-30b-tiangai150-20261204/overlay/site"
export PATH=/usr/local/corex-4.5.0/bin:$PATH LD_LIBRARY_PATH=/usr/local/corex-4.5.0/lib64:${LD_LIBRARY_PATH:-}
shard=$1
board=$2
orders=("bf16 native block" "native block bf16" "block bf16 native" "bf16 block native" "block native bf16" "native bf16 block")
export FLAGOS_T150_DEVICES="$((2*board)),$((2*board+1))"
for arm in ${3:-${orders[$shard]}}; do (
    unset USE_FLAGGEMS FLAGOS_T150_FLOAT_MOE FLAGOS_T150_SPECIALIZED_PREFILL FLAGOS_T150_SPECIALIZED_DECODE FLAGOS_T150_SPECIALIZED_MOE FLAGOS_T150_ATTENTION
    tag=$(basename "$src")-$shard-$arm${4:-}
    echo "$(date -Is) $board $tag"
    mkdir "$src/$tag"
    cd "$src/$tag"
    test ! -e "$root/reports/$tag"
    mkdir repo
    git -C "$parent" archive 3a9fe8294e7a8cf4093a332083e8f65a12136090 | tar xf - -C repo
    export FLAGOS_T150_BENCH_DATA=$PWD/repo/backends/tiangai150/baselines/qwen3-30b-20261204
    tree=$PWD/repo
    mode=bench
    case "$arm" in
    bf16)
        mkdir profile
        tar xzf "$FLAGOS_T150_BENCH_DATA/profiling-sources.tar.gz" -C profile bf16-prefill
        tree=$PWD/profile/bf16-prefill
        export FLAGOS_PROFILE_PORTABLE=0 FLAGOS_PROFILE_QUANT=0 FLAGOS_T150_FLOAT_MOE=1 FLAGOS_T150_ATTENTION=prefill-decode
        mode=float-profile ;;
    native)
        export FLAGOS_PROFILE_PORTABLE=0 FLAGOS_PROFILE_QUANT=1 FLAGOS_T150_ATTENTION=prefill-decode ;;
    block)
        cp "$src"/{direct_v,block_v,pv_policy,online,short,schedule,pv_runtime,head,screen}.py repo/qwen3_int8/
        python3 "$src/inject_ab.py" frozen,full_block127
        export USE_FLAGGEMS=0 FLAGOS_PROFILE_PORTABLE=1 FLAGOS_PROFILE_QUANT=1 FLAGOS_PREFILL_RECORD_GUARD=1
        export FLAGOS_T150_PREFILL_TILE=256x128 FLAGOS_T150_SPECIALIZED_PREFILL=1 FLAGOS_T150_SPECIALIZED_DECODE=1
        export FLAGOS_T150_SPECIALIZED_MOE=1 FLAGOS_T150_TRANSPOSED_V=1 ;;
    *) exit 2 ;;
    esac
    cp "$src"/{stage_eval,stage_qa}.py "$tree/qwen3_int8/"
    sed 's/0 <= i < 280/0 <= i < 376/' "$src/recall.py" > "$tree/qwen3_int8/stage_lookup.py"
    python3 "$src/stage_eval.py" "$src" "$shard" "$tree" "$arm"
    bash repo/qwen3_int8/run_t150_portable.sh "$tree" "$tag" "$mode" --warmup 2 --repeats 64
    job=flagos-t150-$tag
    rc=$(docker wait "$job")
    docker logs "$job" >run.log 2>&1
    docker rm "$job" >/dev/null
    if [[ $rc != 0 ]]; then tail -14 run.log|cut -c1-180; exit 1; fi
    echo "$(date -Is) done $tag"
); done
