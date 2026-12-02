#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=qk-prefill-bf16-guard52-frozen-gate
input="$root/$name-input"
writer_test="$root/qk-prefill-resident-key-writer-v2"
test "$(cat "$writer_test/exit-status")" = 0
printf '%s  %s\n' a7401eabdf8facf6824fcbbdf982e553d4a712392d8d10256c430c629c2ccda1 "$writer_test/entry/report.json" |
    sha256sum --strict --quiet -c
python3 - "$writer_test/entry/report.json" <<'VERIFY_WRITER'
import json, sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_bytes())
assert report['host_device'] == '/dev/davinci0'
for stage in report['trials'].values():
    assert stage['completed'] and len(stage['cases']) == 4 and 'split64' in stage['median_us']
VERIFY_WRITER
all_valid="$root/qk-prefill-resident-all-valid-build"
test "$(cat "$all_valid/exit-status")" = 0
(cd "$all_valid" && sha256sum --strict --quiet -c result-sha256.txt)
wide_descriptors="$root/qk-prefill-resident-wide-build"
test "$(cat "$wide_descriptors/exit-status")" = 0
(cd "$wide_descriptors" && sha256sum --strict --quiet -c result-sha256.txt)
candidate="$root/qk-prefill-bf16-guard52-build"
test "$(cat "$candidate/exit-status")" = 0
(cd "$candidate" && sha256sum --strict --quiet -c result-sha256.txt)
printf '%s  %s\n' 25d380088c62d4d945e6f92464f6dd772c60b54bfb198f3931c9b0753b69dca6 "$candidate/wide-bf16.o" | sha256sum -c --status
printf '%s  %s\n' 673737194aa7a0b4f93a2a92c9018af0d7b82ad1b1e3f1756c2ef02b3e7add1c "$root/qk-prefill-bf16-guard52-replay/report.json" | sha256sum -c --status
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
fast_q="$root/qk-prefill-query-quantize-v3"
grouped="$root/qk-prefill-grouped-fallback"
test "$(cat "$fast_q/exit-status")" = 0
test "$(cat "$grouped/exit-status")" = 0
previous="$root/qk-prefill-grouped-quantize"
prep="$root/qk-prefill-kv-prepare"
test "$(cat "$previous/exit-status")" = 0
test "$(cat "$prep/exit-status")" = 0
measured="$root/qk-prefill-fused-prepare-full"
test "$(cat "$measured/exit-status")" = 0
normalized="$root/qk-prefill-fused-normalize"
test "$(cat "$normalized/exit-status")" = 0
packed="$root/qk-prefill-packed-page-index-tile"
banks="$root/qk-prefill-vector-bank-layout-tile"
test "$(cat "$packed/exit-status")" = 0
test "$(cat "$banks/exit-status")" = 0
latest="$root/qk-prefill-packed-page-index-full"
q_native="$root/qk-prefill-query-native-rounding-v2"
q_factory="$root/qk-prefill-query-input-reduction-input"
test "$(cat "$latest/exit-status")" = 0
test "$(cat "$q_native/exit-status")" = 0
sha256sum --strict --quiet -c <<CHECKSUMS
e63fe2be3742dc238ac1e7e64d8f11afe0f09fce6d24c8b5c05ccafe8e255a82  $latest/entry/report.json
0b5b78eba5f81195b8fb1346816b64596a334c564977e367d02105768c48adb8  $latest/attention_packed_pages.py
16e6a57b82d4075fa1f106f8c191ae24587947f842fcc3812ecfd153443112dd  $latest/prepare_kv_with_plan.py
9838a8618f2ffd6b4f491167c31aa988e9ac45d687b6724c1e872b10ebcd8743  $q_native/entry/report.json
99b5c563cbf19e4adf2b300b5850aa6fe3ca62b9c7be49dd634473ac9f7cba3c  $q_native/fp16_native_clamp.o
d66a87ef0d7080c2c394593fdab5916914b9ef51b370ad953b4f8c3b62596090  $q_native/bf16_native_clamp.o
bbfc5a60863cc451fa27c54dcf07657e65d402680f3d3baa153bf2c83dee8891  $q_native-input/verify_native_rounding.py
8fe0f5acd639f5ed85780042072549a7bbd5d697c8fec723bef2a23d67e9665f  $q_factory/verify_input_reduction.py
1e8b4dba072d2d786ca10dfe8b515ad2796841f82890e416e05ce16d9e47a79d  $packed/packed-index.o
87d9635803022bd124aaf8b13479ab920ca5334a3f0032f2111e0f5a17db6dd0  $packed/packed-index.mlir
99fa9997b06a3ab4c4f0bea50cfde5b648ba508ee97706a4360173ea47cd123c  $packed/tile-report.json
ca4130eedd4745b679e50400d84ccc93641bb947cf2379f1157e794ff51cd9ec  $banks/tile-report.json
8583ad23f26c7ab875bd5c06cf33c88284f62ecfe3a99f201f53967adc875c08  $banks-input/lower_bank_layout.py
04300e368744f4a61e123774cb936665e7720dac577e1a0228ac57838a1aa99f  $current/prefix-flex.mlir
d41e23f0bdaacce187f2d977e069c73fe4da15de82bc098b873065a260f33292  $normalized/entry/report.json
da4f82cfc2e710906c2c5444d878214bcf527691459930e2c7fc564d40082fbd  $normalized/attention_normalized.py
22dc9b7fc07e7710e3e842f9a644159d73a19a1ecc375375f580ea366b984ba8  $normalized/guard_normalized.py
a84d5f64c5243a0e8975ac908eb165ffad0011b484164ba4c4b53ceac07230f4  $measured/attention_fused.py
486147f74dd14d2b469c12704d36cb5305c9bb830eaf7dde3b3c88ee9b553eb2  $measured/guard_qscale_direct.py
fb28855d287aaa5bd75934412851f6ec3e3a83dbbd810a2fcfa98907e1c546a1  $measured/entry/report.json
3ee26b8d9c99896818a7c6c816d36732f260544ff1c24a2017407a2090efc560  $prep-input/prepare_kv.py
c2be823355934095d834ad4e153b36e0dd06ec3eb98eafe999005e3d97997e23  $prep/entry/report.json
83fc48f2f2b6a675706936f786f45a4ae220265206080068037d28d3e6dfdfa1  $previous/entry/report.json
96a28edb76b19ca6f148db5ae7baecffa760f29f8d277b264b7218a9954c0897  $fast_q-input/verify_quantize.py
fde5cb5d96d6c48f229818e143a87bdbbbe8cc1cbce914fde6aca2997ac46432  $fast_q/entry/report.json
9ad7e4f63f6bd4031526e95f7d86e2523e45d6d404c30ebc2124783d28d9069c  $grouped/entry/report.json
162dac64b2e1b484e1a4d2a3ade6746a58b73ce3530e0b325c595d0b807456f1  $current/prefix-flex.o
95c09c58721166f48ccc4c63736c4617fdf9a7e8cfa6ac91c35d460baacc2802  $current/entry/report.json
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
full_input="$root/qk-prefill-packed-native-query-full-input"
ep_build="$root/qk-prefill-in-core-epilogue-masks-tile"
ep_test="$root/qk-prefill-in-core-epilogue-masks-tile"
epilogue_entry="$root/qk-prefill-in-core-epilogue-full-v2-input"
ordered="$root/qk-prefill-kv-head-dispatch"
balance="$root/qk-prefill-balanced-kv-dispatch"
pack="$root/qk-prefill-sparse-rejected-pack"
prior_sparse="$root/qk-prefill-sparse-fallback-full"
vendor_q="$root/qk-prefill-cann-query-guard"
diagnosis="$root/qk-prefill-bf16-q-reference-diagnosis"
test "$(cat "$diagnosis/exit-status")" = 0
printf '%s  %s\n' 9d1d8f3ed431bab2bb96cae4309cac1f3bf3ef7dfa3d3cbd6ff446ea2148163d "$diagnosis/entry/report.json" | sha256sum -c --status
test "$(cat "$vendor_q/exit-status")" = 0
printf '%s  %s\n' b7a40c91df84cf37df22f4dda30fad6317a72251c74e1f03f8435a50401a3551 "$vendor_q/entry/report.json" | sha256sum -c --status
test "$(cat "$prior_sparse/exit-status")" = 0
printf '%s  %s\n' af81a143572dc26351f458f9f7d7dd64ef9678eebc88003eb9a80d3c516d866a "$prior_sparse/entry/report.json" | sha256sum -c --status
test "$(cat "$balance/exit-status")" = 0
printf '%s  %s\n' 0657c2a82863ee6451a977086813c7a198ab24de24dcafd5dcf3b0f836647cbe "$balance/result-sha256.txt" | sha256sum -c --status
(cd "$balance" && sha256sum --quiet -c result-sha256.txt)
test "$(cat "$pack/exit-status")" = 0
writer="$root/qk-prefill-fused-kv-writes-v3"
test "$(cat "$writer/exit-status")" = 0
test "$(cat "$root/qk-prefill-in-core-epilogue-full-v2/exit-status")" = 0
test "$(cat "$ordered/exit-status")" = 0
(cd "$ordered" && sha256sum --quiet -c result-sha256.txt)
sha256sum --quiet -c <<CHECK_DISPATCH
2e57520279936a487f2c2936f05611bd1eaa0824231e7d8a338c856c9fb57e24  $epilogue_entry/prepare_epilogue_dispatch.py
b1df66e637c376e75b6b95288790d23dfd45a2ba645f93858b4eec6714844bab  $epilogue_entry/verify_epilogue_support.py
CHECK_DISPATCH
test "$(cat "$ep_test/exit-status")" = 0
printf '%s  %s\n' 25dd6f91e180d7d88eefbae16c637a64e0ce031577f626d18c185a37576099b2 "$full_input/verify_native_query_full.py" |
    sha256sum -c --status
python3 - "$ep_build" "$ep_test" <<'CHECK_EPILOGUE'
import json, sys
from hashlib import sha256
from pathlib import Path
build, measured = map(Path, sys.argv[1:])
report = json.loads((measured / "epilogue-tile-report.json").read_text())
for mode in ("fp16", "bf16"):
    assert len(report["checks"][mode]) >= 10
    path = build / f"epilogue-{mode}.o"
    assert sha256(path.read_bytes()).hexdigest() == report["binaries_sha256"][mode]
CHECK_EPILOGUE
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
test "$(cat "$root/qk-prefill-resident-all-valid-full-v2/exit-status")" = 0
npu-smi info -t proc-mem -i 0 -c 0 | grep -F 'No process in device.'
mkdir "$output/cache"
cp -a "$wide/triton-cache/." "$output/cache/"
if [[ -d "$root/qk-prefill-resident-shared-graph/cache" ]]; then
    cp -an "$root/qk-prefill-resident-shared-graph/cache/." "$output/cache/"
fi
if [[ -d "$root/qk-prefill-resident-all-valid-full/cache" ]]; then
    cp -an "$root/qk-prefill-resident-all-valid-full/cache/." "$output/cache/"
fi
mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$(command -v npu-smi):/usr/local/sbin/npu-smi:ro")
if [[ -f /etc/ascend_install.info ]]; then
    mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

timeout --kill-after=20s 1320s docker run --rm --pull=never --network none --ipc=private --shm-size=8g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/cache \
    -v "$candidate:/candidate:ro" -v "$input:/variant:ro" -v "$writer_test:/writer-test:ro" -v "$all_valid:/all-valid-build:ro" -v "$wide_descriptors:/wide-descriptors:ro" -v "$root/qk-prefill-cann-query-overlap-full-input:/serial-input:ro" -v "$ordered:/ordered:ro" -v "$epilogue_entry:/epilogue-entry:ro" -v "$full_input:/native-full:ro" -v "$ep_build:/ep-build:ro" -v "$ep_test:/ep-tested:ro" -v "$measured:/measured:ro" -v "$normalized:/normalized:ro" -v "$packed:/packed:ro" -v "$latest:/latest:ro" -v "$q_native:/q-native:ro" -v "$q_native-input:/q-native-input:ro" -v "$q_factory:/q-factory:ro" -v "$root/qk-prefill-page-kv-full-input:/joined:ro" -v "$ready:/page-ready:ro" -v "$p_layout:/p-layout:ro" -v "$scale_pair:/scale-pair:ro" -v "$causal:/causal:ro" -v "$no_cap:/no-cap:ro" -v "$no_cap-input:/cap-input:ro" -v "$scale_pair-input:/scale-pair-input:ro" -v "$root/qk-prefill-k-scale-staged:/staged:ro" -v "$root/qk-prefill-cann-vendor-full-input:/vendor-input:ro" -v "$output:/result" -v "$unit:/unitflag-link:ro" -v "$variant:/precision:ro" -v "$root/qk-prefill-unitflag-half-prob-full-input:/precision-input:ro" \
    -v "$prior-input:/prior:ro" -v "$wide-input:/wide-input:ro" -v "$root/input:/baseline:ro" \
    -v "$balance:/balanced-orders:ro" -v "$pack:/pack-data:ro" -v "$pack-input:/pack:ro" \
    -v "$vendor_q:/vendor-q-proof:ro" -v "$vendor_q-input:/vendor-q:ro" \
    -v "$writer:/writer-data:ro" -v "$writer-input:/writer:ro" \
    -v "$kv-input:/kv:ro" \
    -v "$root/headwise-pair-prefix-layout-input:/layout:ro" -v "$root/headwise-pv-half-writeback-input:/timing:ro" \
    -v "$root/headwise-pv-pairs-factored-input:/paired-proof:ro" \
    -v "$root/qk-prefill-narrow-prefix-v2-input:/diag:ro" -v "$root/headwise-mass-guard-prefix-trace-input:/trace-carried:ro" -v "$root/headwise-prefill-trace-v2-input:/trace-base:ro" \
    -v "$project/reports/attention-fp16-control-OjSidE:/control:ro" \
    -v "$project/reports/prefill-av-qdq-7ZZPtu/native:/fixture:ro" \
    -v "$tile:/query-tile:ro" \
    -v "$scale_direct:/scale-direct:ro" -v "$current:/current:ro" -v "$fast_q-input:/q-quant-input:ro" -v "$prep-input:/kv-prepare-input:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/epilogue-entry:/native-full:/wide-input/overlay:/opt/flagos-flagtree:/variant:/result:/writer:/pack:/vendor-q:/normalized:/latest:/q-native-input:/q-factory:/cap-input:/diag:/trace-carried:/trace-base:/scale-pair-input:/kv:/vendor-input:/kv-prepare-input:/q-quant-input:/precision-input:/prior:/wide-input:/layout:/timing:/paired-proof:/baseline:/control${PYTHONPATH:+:$PYTHONPATH}"
    python3 /epilogue-entry/prepare_epilogue_dispatch.py /latest/attention_packed_pages.py /latest/prepare_kv_with_plan.py /result
    python3 /variant/sparse_fallback.py /result/attention_epilogue.py /result/attention_sparse_fallback.py
    python3 /variant/build_pool_entry.py /result/attention_sparse_fallback.py
    python3 /variant/build_graph_probe.py /serial-input/verify_kv_head_dispatch_full.py /result/verify_resident.py
    python3 /variant/adjust_guard.py /result
    timeout --kill-after=15s 990s python3 -u /result/verify_resident.py --output /result/entry
' > "$output/worker.log" 2>&1
