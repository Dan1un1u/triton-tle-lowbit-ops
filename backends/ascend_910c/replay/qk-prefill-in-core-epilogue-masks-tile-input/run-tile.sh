#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=qk-prefill-in-core-epilogue-masks-tile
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
tile="$root/qk-prefill-query-direct-tile-v2"
direct="$root/qk-prefill-query-direct-full-v2"
scale="$root/qk-prefill-scale-block-pack"
scale_direct="$root/qk-prefill-qscale-direct-tile"
measured_scale="$root/qk-prefill-qscale-direct-full-v2"
test "$(cat "$tile/exit-status")" = 0
test "$(cat "$direct/exit-status")" = 0
test "$(cat "$scale/exit-status")" = 0
test "$(cat "$scale_direct/exit-status")" = 0
test "$(cat "$measured_scale/exit-status")" = 0
test "$(cat "$no_cap/exit-status")" = 0
test "$(cat "$causal/exit-status")" = 0
test "$(cat "$scale_pair/exit-status")" = 0
test "$(cat "$ready/exit-status")" = 0
test "$(cat "$p_layout/exit-status")" = 0
current="$root/qk-prefill-unitflag-reuse-full"
test "$(cat "$current/exit-status")" = 0
sha256sum --strict --quiet -c <<CHECKSUMS
04300e368744f4a61e123774cb936665e7720dac577e1a0228ac57838a1aa99f  $current/prefix-flex.mlir
162dac64b2e1b484e1a4d2a3ade6746a58b73ce3530e0b325c595d0b807456f1  $current/prefix-flex.o
56c4498cd7b17406a7eab107c15fa2099a525b59eaf4c993d03f2b7de13a9ffa  $no_cap/entry/report.json
622859d7d5e58b498c9add13285011a0c959026b0fbd99d8325a9e5d53ff259d  $no_cap/no-cap.o
89985b83838ab1deedfdc603b42a227ff6d0aafc03afd4b1263499e0d3230fb7  $tile/query-direct.o
4452cc13f4fcfaa914a4cecf6c7bf6a7f1658b20d0aba2bc697af23403a82979  $tile/fixed-origin-tile-report.json
77dbd9f13f52b6ac9ecdb4f7c82b37c0d106093bcb0bca41e163672518d4e62c  $tile/tile-report.json
40e3203b8bd13dfb707478e82c28501a8d2b09d3f74e96ef9b909ac958e1e2cd  $direct/entry/report.json
b747f5b3b6e4e51ef7a51223a5167ee20e8c65f119417ecad0794c2e349b884b  $scale/entry/report.json
38ebcfd1a2be96e1b14662e8699f5858cdc2da9b368e866ef45fb55e49ee869c  $scale_direct/qscale-direct.o
3e8d5a87bda3187e62ec35122d5e588c3ac17f2d9619fc6fa96a009ad17ce04d  $scale_direct/tile-report.json
96b00cda6a962937dcedc5b69cd87a32e77af8505a97662e6b7b902a8b5e1ddb  $measured_scale/entry/report.json
a378b5cdc3e673e6a92c88e2fb4aeb0688cfcccc823821e9c3cc2aaeadfcdb37  $scale_direct/qscale-direct.mlir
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
packed="$root/qk-prefill-packed-page-index-tile"
test "$(cat "$packed/exit-status")" = 0
sha256sum --strict --quiet -c <<CHECK_PACKED
87d9635803022bd124aaf8b13479ab920ca5334a3f0032f2111e0f5a17db6dd0  $packed/packed-index.mlir
1e8b4dba072d2d786ca10dfe8b515ad2796841f82890e416e05ce16d9e47a79d  $packed/packed-index.o
99fa9997b06a3ab4c4f0bea50cfde5b648ba508ee97706a4360173ea47cd123c  $packed/tile-report.json
CHECK_PACKED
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
    -v "$input:/variant:ro" -v "$packed:/packed:ro" -v "$root/qk-prefill-packed-page-index-tile-input:/page-pack-input:ro" -v "$root/qk-prefill-page-kv-full-input:/joined:ro" -v "$ready:/page-ready:ro" -v "$p_layout:/p-layout:ro" -v "$scale_pair:/scale-pair:ro" -v "$causal:/causal:ro" -v "$no_cap:/no-cap:ro" -v "$no_cap-input:/cap-input:ro" -v "$scale_pair-input:/scale-pair-input:ro" -v "$root/qk-prefill-k-scale-staged:/staged:ro" -v "$root/qk-prefill-cann-vendor-full-input:/vendor-input:ro" -v "$output:/result" -v "$unit:/unitflag-link:ro" -v "$variant:/precision:ro" -v "$root/qk-prefill-unitflag-half-prob-full-input:/precision-input:ro" \
    -v "$prior-input:/prior:ro" -v "$wide-input:/wide-input:ro" -v "$root/input:/baseline:ro" \
    -v "$kv-input:/kv:ro" \
    -v "$root/headwise-pair-prefix-layout-input:/layout:ro" -v "$root/headwise-pv-half-writeback-input:/timing:ro" \
    -v "$root/headwise-pv-pairs-factored-input:/paired-proof:ro" \
    -v "$root/qk-prefill-narrow-prefix-v2-input:/diag:ro" -v "$root/headwise-mass-guard-prefix-trace-input:/trace-carried:ro" -v "$root/headwise-prefill-trace-v2-input:/trace-base:ro" \
    -v "$project/reports/attention-fp16-control-OjSidE:/control:ro" \
    -v "$project/reports/prefill-av-qdq-7ZZPtu/native:/fixture:ro" \
    -v "$tile:/query-tile:ro" \
    -v "$scale_direct:/scale-direct:ro" -v "$current:/current:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/wide-input/overlay:/opt/flagos-flagtree:/variant:/result:/page-pack-input:/cap-input:/diag:/trace-carried:/trace-base:/scale-pair-input:/kv:/vendor-input:/precision-input:/prior:/wide-input:/layout:/timing:/paired-proof:/baseline:/control${PYTHONPATH:+:$PYTHONPATH}"
    sdk=/usr/local/Ascend/cann-9.0.0
    compiler="$sdk/tools/bishengir/bin/bishengir-compile"
    lib=$(PYTHONPATH=/opt/flagos-flagtree python3 -c "from triton.backends.ascend.compiler import get_libdevice; print(get_libdevice())" | tail -n 1)
    test -f "$lib"
    python3 /variant/lower_in_core_epilogue.py /packed/packed-index.mlir /result/epilogue.mlir
    : > /result/compiled-epilogue-arms.txt
    for mode in fp16 bf16; do
        options=()
        if [[ "$mode" == bf16 ]]; then options+=(-DFLAGOS_BF16=1); fi
        if ! bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
            "${options[@]}" -emit-llvm -c /variant/prefill_epilogue.cce -o "/result/epilogue-$mode.bc" \
            >"/result/$mode-cce.log" 2>&1; then
            sed -n "1,40p" "/result/$mode-cce.log"
            continue
        fi
        if "$compiler" /result/epilogue.mlir --target=Ascend910_9382 \
            --enable-hfusion-compile=false --enable-hivm-compile=false \
            --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
            "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/staged/deq_k_scale.bc \
            --link-aicore-bitcode=/scale-pair/odd_scale_slot.bc --link-aicore-bitcode=/unitflag-link/qk_layout.bc \
            --link-aicore-bitcode=/causal/causal_mask.bc --link-aicore-bitcode=/query-tile/load_query.bc \
            --link-aicore-bitcode=/scale-direct/gather_qscale.bc "--link-aicore-bitcode=/result/epilogue-$mode.bc" \
            -o "/result/epilogue-$mode" >"/result/$mode-build.log" 2>&1 \
            && ! grep -qi "error:" "/result/$mode-build.log" && test -s "/result/epilogue-$mode.o"; then
            printf "%s\n" "$mode" >> /result/compiled-epilogue-arms.txt
            sha256sum "/result/epilogue-$mode.o"
        else
            sed -n "1,40p" "/result/$mode-build.log"
        fi
    done
    test -s /result/compiled-epilogue-arms.txt
    timeout --kill-after=15s 220s python3 -u /variant/verify_in_core_epilogue_tile.py
' > "$output/worker.log" 2>&1
