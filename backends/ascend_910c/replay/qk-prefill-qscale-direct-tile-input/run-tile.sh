#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=qk-prefill-qscale-direct-tile
input="$root/$name-input"
output="$root/$name"
prior="$root/qk-prefill-narrow-full-v3"
unit="$root/qk-prefill-unitflag-v3"
variant="$root/qk-prefill-unitflag-half-prob-v2"
wide="$root/headwise-prefill-mass-guard-split"
kv="$root/qk-prefill-page-kv-write"
test "$(cat "$prior/exit-status")" = 0
test "$(cat "$wide/entry-exit-status")" = 0
test "$(cat "$unit/exit-status")" = 0
test "$(cat "$variant/exit-status")" = 0
test "$(cat "$root/qk-prefill-joined-tail/exit-status")" = 0
test "$(cat "$kv/exit-status")" = 0
ready="$root/qk-prefill-page-ready"
p_layout="$root/qk-prefill-p-contiguous"
scale_pair="$root/qk-prefill-scale-slot-reuse"
causal="$root/qk-prefill-causal-pair-v2"
no_cap="$root/qk-prefill-causal-no-cap"
query="$root/qk-prefill-query-direct-tile-v2"
test "$(cat "$query/exit-status")" = 0
test "$(cat "$no_cap/exit-status")" = 0
test "$(cat "$causal/exit-status")" = 0
test "$(cat "$scale_pair/exit-status")" = 0
test "$(cat "$ready/exit-status")" = 0
test "$(cat "$p_layout/exit-status")" = 0
sha256sum --strict -c --status <<CHECKSUMS
56c4498cd7b17406a7eab107c15fa2099a525b59eaf4c993d03f2b7de13a9ffa  $no_cap/entry/report.json
622859d7d5e58b498c9add13285011a0c959026b0fbd99d8325a9e5d53ff259d  $no_cap/no-cap.o
89985b83838ab1deedfdc603b42a227ff6d0aafc03afd4b1263499e0d3230fb7  $query/query-direct.o
5369ebd3063ce2bb713059f867aed0f449447cb39fa80cefd35b8418646342c5  $query/query-direct.mlir
3d5d6c9ec02af0f67c7116a30627984936d6580bdce585f513ef96d7267d9b84  $query/load_query.bc
6726e42e6dfef816116035bb189cbdb4d71f08183e3740df8ed310cced4188a4  $causal/entry/report.json
1ec4c3f39dd93be789b087db84c1ad920ac125f9571f8a2dd674de10ace4771a  $causal/causal-pair.o
d0c28e67e4c3f9f8b6f3bd2ee7d7aa79d0706cd231d31c867d17df8e7ceaaebc  $causal/attention_causal_tail.py
3098162ae82ecbabae4127b3df939b6e27a54fa46ce3c2e3d78de2675762606a  $scale_pair/entry/report.json
2530caa56404363ba81f7cfb8bb0ea50aead6f7272cde34374da85128e310427  $scale_pair/pair-scales.o
7d1622ae6530fe94e3a4444664f0d2f7a72761fc4281a67416dd0600e5592ec3  $unit/unitflag.o
ab3bc0d5359d098f977a8b4df7e1e09f942959c3fbd38a4bb0ba42c1731c3026  $root/qk-prefill-joined-tail/entry/report.json
7f522f445eea7fc07933bbf50763bf45db7a9791f5ad6839748887f16e4c90b7  $root/qk-prefill-page-kv-full-input/attention_joined_tail.py
c7de9ced7d695cf7c317245c0a93802a60b68c63dad58865d18e3047fee0ebe8  $kv-input/kv_tile.py
8fc95e7b0fb9780da0670894114b42f29927fe8db1a7c665ec9d85c3b867ae43  $kv/entry/report.json
CHECKSUMS
python3 - "$variant" <<'PY'
import json, sys
from hashlib import sha256
from pathlib import Path
p = Path(sys.argv[1])
report = json.loads((p / 'half_prob_tile_report.json').read_bytes())
for arm in ('half_mul', 'half_exp'):
    digest = sha256((p / (arm + '.o')).read_bytes()).hexdigest()
    for case in ('dense', 'missing'):
        row = report['native'][arm][case]
        assert row['binary_sha256'] == digest
        assert row['outputs']['scores']['exact'] == 65536
    lineage = report['lowering'][arm]
    assert lineage['mixed_cube_ir_sha256'] == lineage['base_cube_ir_sha256']
PY
printf '%s  %s\n' 0a8608002d9f95e12c870b5e21b1ae77741b79c2f94a1a4bb1d99db4569d2c06 "$prior-input/verify_full.py" |
    sha256sum -c --status
(cd "$wide-input/overlay/quant_attention" && sha256sum -c --status "$wide/source-sha256.txt")
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{index .Config.Labels "flagos.project"}}' "$image") == qwen3-int8-2507 ]]
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
mkdir "$output"
cleanup() {
    local status=$?
    if [[ -s "$output/container.cid" ]]; then
        docker stop --time 12 "$(cat "$output/container.cid")" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" > "$output/exit-status"
}
trap cleanup EXIT

exec 9>"$project/logs/ascend-baselines.lock"
flock -w 1000 9
npu-smi info -t proc-mem -i 0 -c 0 | grep -F 'No process in device.'
mkdir "$output/cache"
cp -a "$wide/triton-cache/." "$output/cache/"
mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

timeout --kill-after=20s 1320s docker run --rm --pull=never --network none --ipc=private --shm-size=8g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/cache \
    -v "$input:/variant:ro" -v "$root/qk-prefill-page-kv-full-input:/joined:ro" -v "$ready:/page-ready:ro" -v "$p_layout:/p-layout:ro" -v "$scale_pair:/scale-pair:ro" -v "$causal:/causal:ro" -v "$no_cap:/no-cap:ro" -v "$no_cap-input:/cap-input:ro" -v "$scale_pair-input:/scale-pair-input:ro" -v "$root/qk-prefill-k-scale-staged:/staged:ro" -v "$root/qk-prefill-cann-vendor-full-input:/vendor-input:ro" -v "$output:/result" -v "$unit:/unitflag-link:ro" -v "$variant:/precision:ro" -v "$root/qk-prefill-unitflag-half-prob-full-input:/precision-input:ro" \
    -v "$prior-input:/prior:ro" -v "$wide-input:/wide-input:ro" -v "$root/input:/baseline:ro" \
    -v "$kv-input:/kv:ro" \
    -v "$root/headwise-pair-prefix-layout-input:/layout:ro" -v "$root/headwise-pv-half-writeback-input:/timing:ro" \
    -v "$root/headwise-pv-pairs-factored-input:/paired-proof:ro" \
    -v "$root/qk-prefill-narrow-prefix-v2-input:/diag:ro" -v "$root/headwise-mass-guard-prefix-trace-input:/trace-carried:ro" -v "$root/headwise-prefill-trace-v2-input:/trace-base:ro" \
    -v "$project/reports/attention-fp16-control-OjSidE:/control:ro" \
    -v "$project/reports/prefill-av-qdq-7ZZPtu/native:/fixture:ro" \
    -v "$query:/query-tile:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/wide-input/overlay:/opt/flagos-flagtree:/variant:/cap-input:/diag:/trace-carried:/trace-base:/scale-pair-input:/kv:/vendor-input:/precision-input:/prior:/wide-input:/layout:/timing:/paired-proof:/baseline:/control${PYTHONPATH:+:$PYTHONPATH}"
    echo "d6b173228edd53e97cc4c16d58f6363181face9eeced2a581b205de3ec85a5eb  /p-layout/contiguous.o" | sha256sum -c --status
    sdk=/usr/local/Ascend/cann-9.0.0
    compiler="$sdk/tools/bishengir/bin/bishengir-compile"
    lib=$(PYTHONPATH=/opt/flagos-flagtree python3 -c "from triton.backends.ascend.compiler import get_libdevice; print(get_libdevice())" | tail -n 1)
    test -f "$lib"
    python3 /variant/lower_qscale_direct.py /query-tile/query-direct.mlir /result/qscale-direct.mlir
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        -emit-llvm -c /variant/gather_qscale.cce -o /result/gather_qscale.bc >/result/gather_qscale.build.log 2>&1
    "$compiler" /result/qscale-direct.mlir --target=Ascend910_9382 \
        --enable-hfusion-compile=false --enable-hivm-compile=false \
        --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
        "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/staged/deq_k_scale.bc \
        --link-aicore-bitcode=/unitflag-link/qk_layout.bc --link-aicore-bitcode=/scale-pair/odd_scale_slot.bc --link-aicore-bitcode=/causal/causal_mask.bc \
        --link-aicore-bitcode=/query-tile/load_query.bc --link-aicore-bitcode=/result/gather_qscale.bc \
        -o /result/qscale-direct >/result/qscale-direct.build.log 2>&1
    if grep -qi "error:" /result/qscale-direct.build.log; then cat /result/qscale-direct.build.log >&2; exit 2; fi
    test -s /result/qscale-direct.o
    sha256sum /result/qscale-direct.o
    timeout --kill-after=10s 130s python3 -u /variant/verify_scale_direct.py
' > "$output/worker.log" 2>&1
