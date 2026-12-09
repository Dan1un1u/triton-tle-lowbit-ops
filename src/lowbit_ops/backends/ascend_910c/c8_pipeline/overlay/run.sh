#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=c8-decode-host-compat-v2
previous="$root/qk-prefill-mid-cast-combined-ab"
test "$(cat "$previous/exit-status")" = 0
printf '%s  %s\n' 52b81e0d0dfce41cef10f528ac017b93fecdd35f7b6676e7977050e1c8fd9d0d "$previous/optimized/optimized.json" | sha256sum -c --status
kwriter="$root/qk-prefill-mid-kv-exact-cast-v2"
test "$(cat "$kwriter/exit-status")" = 0
printf '%s  %s\n' 142984d0eca4c9e3b78b0e4bef4b064aaefe75d89fafedf164ec93551e8b524b "$kwriter/dense-writer.o" | sha256sum --strict --quiet -c -
python3 - "$kwriter/report.json" <<'CHECK_KV_CAST'
import json,sys
report=json.load(open(sys.argv[1]))
assert report["completed"] and report["kv_sha256"] == "142984d0eca4c9e3b78b0e4bef4b064aaefe75d89fafedf164ec93551e8b524b"
assert len(report['cases']) == 8
assert all(r['same_baseline'] and r['reference']['max_tile_l2'] < 0.01 for r in report['cases'])
CHECK_KV_CAST
qcast="$root/qk-prefill-mid-q-cast"
qgate="$root/qk-prefill-mid-exact-cast-gate"
test "$(cat "$qcast/exit-status")" = 0
test "$(cat "$qgate/exit-status")" = 0
sha256sum --strict --quiet -c <<VERIFY_CAST
0d4ace2d16dd5f8ad91c91aba98465802940b89d81840d823131fba4a35f39f1  $qcast/exact-cast.o
9d3d9bf65dcc277a2a27ba786a69ab01e3a9d34b501064a89b76f0ee509ead19  $qcast/report.json
VERIFY_CAST
python3 - "$qgate/report.json" <<'CHECK_CAST'
import json,sys
report=json.load(open(sys.argv[1]))
assert report['completed'] and report['q_sha256']=='0d4ace2d16dd5f8ad91c91aba98465802940b89d81840d823131fba4a35f39f1'
assert len(report['cases'])==8
assert all(r['same_baseline'] and r['reference']['max_tile_l2']<0.01 for r in report['cases'])
CHECK_CAST
mid="$root/qk-prefill-mid-prefix-replay-v2"
test "$(cat "$mid/exit-status")" = 0
test -s "$mid/report.json"
test "$#" = 1
previous_route="$root/tle-e2e-decode-route-ab"
test "$(cat "$previous_route/exit-status")" = 0
route_runtime="$root/tle-e2e-decode-route-ab-input"
latest_route="$previous_route/optimized"
printf '%s  %s\n' c724f6882840f6e71a6d7405c96618cde4e7d48b598def7785d777fa1ec78f47 "$latest_route/optimized.json" | sha256sum --strict --quiet -c -
prior="$root/tle-e2e-decode-down-ab-v2"
test "$(cat "$prior/exit-status")" = 0
test -s "$prior/optimized/optimized.json"
grep -q 'Replaying aclgraph' "$prior/optimized/aclgraph.txt"
down_ab_runtime="$root/tle-e2e-decode-down-ab-v2-input"
projection_probe_input="$root/tle-decode-projection-tails-v2-input"
route_probe="$root/tle-decode-route-single-token-v2"
route_probe_input="$root/tle-decode-route-single-token-v2-input"
test "$(cat "$route_probe/exit-status")" = 0
printf '%s  %s\n' 9db14399e4fd32eb132c65d0e33252b585674293ff82bddccc189d57fd2cdb0f "$route_probe/report.json" | sha256sum --strict --quiet -c -
python3 - "$route_probe/report.json" <<'CHECK_ROUTE'
import json, sys
j = json.load(open(sys.argv[1]))
assert j["completed"] and j["median_us"]["parallel4"] < j["median_us"]["stock"]
assert len(j["checks"]["parallel4"]) == j["cases"] == 32
for r in j["checks"]["parallel4"]:
    assert r["rows_exact"] and r["prefix_exact"] and r["zeros_match"]
    assert max(r["relative_l2"], r["scale_relative_l2"]) < 0.01
CHECK_ROUTE
input="$root/$name/w8a8-input"
gate_input="$root/tle-e2e-decode-gate-up-optimized-input"
down_input="$root/tle-decode-down-route-ids-input"
down_probe="$root/tle-decode-down-route-ids"
test "$(cat "$down_probe/exit-status")" = 0
printf '%s  %s\n' bac3aeeefa6a6644e940b23d47f5084781f00be61eb210b65a8c7f8fd97c58f4 "$down_probe/report.json" | sha256sum --strict --quiet -c -
python3 - "$down_probe/report.json" <<'CHECK_DOWN'
import json, sys
j = json.load(open(sys.argv[1]))
assert j["completed"]
m = j["stream"]["median_us"]
assert min(m,key=m.get) == "route_ids256" and m["route_ids256"] < m["cann"]
for check in (j["stream"]["check"],j["hot"]["check"],j["same_graph_update_and_restore"]):
    assert max(row["relative_l2"] for row in check["route_ids256"]) < 0.01
CHECK_DOWN
trace_code="$root/tle-e2e-decode-profile-input"
micro="$root/tle-decode-moe8-gate-up-v2"
micro_input="$root/tle-decode-moe8-gate-up-v2-input"
test "$(cat "$micro/exit-status")" = 0
printf '%s  %s\n' 0a9738a76df98471ae19b274058b72490555bcd19f2277107c12c5c197e5ed81 "$micro/report.json" | sha256sum --strict --quiet -c -
python3 - "$micro/report.json" <<'CHECK_SMALL'
import json, sys
j = json.load(open(sys.argv[1]))
assert j["completed"] and j["raw_exact"]["cann_nz_int32"]
assert j["median_us"]["cann_nz_int32"] < j["median_us"]["cann_fused"]
assert max(x["cann_nz_int32"]["relative_l2"] for x in j["checks"].values()) < 0.01
CHECK_SMALL
integrated="$root/tle-attention-gemm-e2e-input"
integrated_result="$root/tle-attention-gemm-e2e"
test "$(cat "$integrated_result/exit-status")" = 0
printf '%s  %s\n' f37f73c8e0fd519c793299f4c3209bb736225206548dc1811c057bd7841272dc "$integrated_result/report.json" | sha256sum --strict --quiet -c -
attention_input="$root/qk-prefill-physical-v-vllm-input"
attention_runtime="$root/qk-prefill-physical-v-vllm"
reference_input="$root/tle-e2e-reference-input"
reference_result="$root/tle-e2e-reference"
gemm_base="$root/tle-grouped-gemm-live-route-v2-input"
dma_source="$root/tle-grouped-gemm-mte3-wide-full-input"
metadata="$root/tle-grouped-gemm-mte3-fused-meta-input"
clear="$root/tle-grouped-gemm-mte3-meta-clear-input"
gemm_build="$root/tle-grouped-gemm-mte3-wide-build"
gemm_build_16k="$root/profile-32k-tle-down-16k-build-v1"
residency_build="$root/profile-32k-prefill-down-b-residency-build-v2"
test "$(cat "$residency_build/exit-status")" = 0
printf '%s  %s\n' b6e05875b6a66aaecb0e3cd52a7688c1f9e538b9a0dd24af5a6d35f163b44e84 "$residency_build/bundle.o" af52af2b3639a3b344b70faa0a78071b7a4c383c03a9af5fe29be09c2c9a4777 "$residency_build/resident.o" | sha256sum -c --status
gemm_column="$root/profile-32k-down-column-major-build-v1"
test "$(cat "$gemm_column/exit-status")" = 0
(cd "$gemm_column" && sha256sum --strict --quiet -c result-sha256.txt)
printf '%s  %s\n' a85a16b3a9738358051ffae5422286e384aaf5d404fd1baf03ab8486d09e3220 "$gemm_column/column-32.o" | sha256sum -c --status
gemm_build_32k="$root/profile-32k-tle-down-32k-build-v1"
test "$(cat "$gemm_build_32k/exit-status")" = 0
(cd "$gemm_build_32k" && sha256sum --strict --quiet -c result-sha256.txt)
printf "%s  %s\n" b8d7536a231e5819552a4787c05e89225a25e9ea27af0dbd3022c5b9d280fd01 "$gemm_build_32k/direct.o" | sha256sum -c --status
test "$(cat "$gemm_build_16k/exit-status")" = 0
(cd "$gemm_build_16k" && sha256sum --strict --quiet -c result-sha256.txt)
printf "%s  %s\n" 8f3deb2c7f515fed024a50a4e41f21aa468ee9c866893f4643e22ceb9a8b789d "$gemm_build_16k/direct.o" | sha256sum -c --status
gemm_check="$root/tle-grouped-gemm-mte3-meta-clear-paired"
for r in "$attention_runtime" "$gemm_build" "$gemm_check"; do
    test "$(cat "$r/exit-status")" = 0
done
sha256sum --strict --quiet -c <<CHECK_INTEGRATION
25dfa7817a782d9031e5558a28a2416e9467c31096eb2d9ab6664ef99490ee45  $attention_runtime/report.json
279eaf75f239c58af100a749bb3ae1dbe03c7b0244f1edfe02fa3c5725a3457f  $gemm_check/report.json
de6d9f670c9762279cdf92422b8af333ec9514b58d6e9c311f4f85e46f63e6eb  $gemm_build/direct.o
CHECK_INTEGRATION
test -s "$reference_input/e2e_bench_common.py"
old_runtime="$root/qk-prefill-resident-all-valid-vllm-input"
prior_prefix="$root/cann-moe-decode-prefix-vllm"
test "$(cat "$prior_prefix/exit-status")" = 0
printf "%s  %s\n" 4b848847e96d539be4f1b6d2f9355cc5601d9327a5401939d32f4bb79ae7d8aa "$prior_prefix/report.json" | sha256sum -c --status
wide_descriptors="$root/qk-prefill-resident-all-valid-build"
test "$(cat "$wide_descriptors/exit-status")" = 0
(cd "$wide_descriptors" && sha256sum --strict --quiet -c result-sha256.txt)
candidate="$root/qk-prefill-bf16-guard52-build"
test "$(cat "$candidate/exit-status")" = 0
(cd "$candidate" && sha256sum --strict --quiet -c result-sha256.txt)
printf '%s  %s\n' 25d380088c62d4d945e6f92464f6dd772c60b54bfb198f3931c9b0753b69dca6 "$candidate/wide-bf16.o" | sha256sum -c --status
printf '%s  %s\n' 673737194aa7a0b4f93a2a92c9018af0d7b82ad1b1e3f1756c2ef02b3e7add1c "$root/qk-prefill-bf16-guard52-replay/report.json" | sha256sum -c --status
physical="$root/qk-prefill-resident-v-bf16-epilogue-build"
validated="$root/qk-prefill-physical-v-nz-paired-gate-v2"
base_variant="$root/qk-prefill-bf16-guard52-vllm-input"
test "$(cat "$physical/exit-status")" = 0
(cd "$physical" && sha256sum --strict --quiet -c result-sha256.txt)
printf '%s  %s\n' 64e007f7f6eee51cc9726e2909c75cde75ba500634dd7e6f99b2ca528587bbd4 "$physical/wide-bf16.o" | sha256sum -c --status
test "$(cat "$validated/exit-status")" = 0
python3 - "$validated/report.json" <<'VERIFY_SINGLE_OPERATOR'
import json, sys
with open(sys.argv[1]) as stream:
    report = json.load(stream)
assert report["completed"] and report["rounds"] == 48
assert report["shape"] == [8192, 32768, 64, 128]
assert set(report["ranks"]) == {"0", "1"}
assert report["binary_sha256"]["packed_resident"] == "64e007f7f6eee51cc9726e2909c75cde75ba500634dd7e6f99b2ca528587bbd4"
for rank in report["ranks"].values():
    for arm in ("packed_pv_ready", "packed_pv_update"):
        assert all(case[arm]["finite"] and case[arm]["complete"] < 0.01
                   and case[arm]["same_packed_contract"] < 0.01 for case in rank["checks"].values())
VERIFY_SINGLE_OPERATOR
output="$root/$name/w8a8"
prefill_swiglu="$root/swiglu-prefill-tile32"
prefill_fixpipe="$root/prefill-fixpipe"
tile32_sha=e98bd923f8f5b3d35f8430e81ca64884242ba904e2134a1343ae33cd7359d6bf
if [[ -f "$input/c8-candidate.json" ]]; then
    tile32_sha=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["native_objects"]["tile32-tree.o"])' \
        "$input/c8-candidate.json")
fi
printf '%s  %s\n' "$tile32_sha" "$prefill_swiglu/tile32-tree.o" | sha256sum -c --status
swiglu="$root/profile-32k-swiglu-quant-native-vector-v1"
test "$(cat "$swiglu/exit-status")" = 0
printf '%s  %s\n' f7d6b523724f3894e7ab73d588f412b252c00ee4bad7e7ec32c433c90e94fa41 "$swiglu/report.json" 3dc089e20bb17771422ed9f601a71d3e2655da4e8420bf55cb9a80bcb1b29f8f "$swiglu/swiglu-quant.o" | sha256sum -c --status
native_down="$root/profile-32k-native-expert-down-cube-v1"
test "$(cat "$native_down/exit-status")" = 0
printf '%s  %s\n' ff2481128f48758f0971d8520caac8a53474885ccd4e052f86914a17c7f3f854 "$native_down/down_native_cube.o" | sha256sum -c --status
aiv_out="$root/profile-32k-oproj-reduce-aiv-out-of-place-v1"
test "$(cat "$aiv_out/exit-status")" = 0
printf '%s  %s\n' 82458b62424bbb8d8f38ecd00e1ee37f239b1fe14890e362693c0bb83b30995d "$aiv_out/hccl_aiv_out_of_place.so" | sha256sum -c --status
printf '%s  %s\n' ab002fb1e056ad1dcf58008bbd4f86750e04093732de7d62eb523cbc4ffe2ee9 "$aiv_out/default/report.json" | sha256sum -c --status
qkv_native="$root/profile-32k-oproj-reduce-qkv-norm-native-vector-v3"
test "$(cat "$qkv_native/exit-status")" = 0
printf '%s  %s\n' 4d0c77231dc14ee3db541ead8feb61f7ff33e5d50ba03368fd2d438d70d39eb6 "$qkv_native/qkv-native.o" | sha256sum -c --status
printf '%s  %s\n' 63681197c71cd7d04c4077f7658972aec70e71d8b72c11bb18a89aae9896ab80 "$qkv_native/report.json" | sha256sum -c --status
wide_run="$root/qk-prefill-resident-all-valid-full-v2"
wide_source="$root/qk-prefill-resident-all-valid-full-v2-input"
logical="$root/qk-prefill-logical-dense-entry"
dense="$root/qk-prefill-logical-dense-copy"
scales="$root/headwise-prefill-vllm-v2/value-head-scales.json"
wheel="$project/reports/quant-attention-20261128-045520-wlan/triton_w4a8_migration-0.1.0-py3-none-any.whl"
for report in "$wide_run" "$logical" "$dense"; do
    test "$(cat "$report/exit-status")" = 0
done
test -s "$wheel"
test -d "$project/models/float"
test -d "$project/models/int8"
sha256sum --strict --quiet -c <<RUNTIME_INPUT
82d8d9218c7ec411523e9351054007fbc3f1676c732885c2e9c63703c97dc633  $logical/attention_logical_entry.py
128f374b41af71f996e6b5fd3a10772a48732dacd4392be658890e99c666039e  $dense/prepare_dense_logical_pages.py
7fcfab59cc2449a5b0a452a0797150553cc8582c46fe9d02c03343576be31916  $scales
RUNTIME_INPUT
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
half="$root/profile-32k-prefill-down-fp16-handoff-build-v1"
half_proof="$root/profile-32k-prefill-down-fp16-handoff-probe-v1"
test "$(cat "$half/exit-status")" = 0
test "$(cat "$half_proof/exit-status")" = 0
printf '%s  %s\n' b127adb4195bac02e7f48a2a8d750cb430c6bf3b21d80a3bfe6dc0ae5a610d1b "$half/half.o" c7b72e3db1424981a33d2d648780f9ac18b07c54e0df201eb5f7100a4e8d3704 "$half_proof/report.json" | sha256sum -c --status
shared="$root/c8-shared-main-k-build-v2"
test "$(cat "$shared/driver.status")" = 0
(cd "$shared" && sha256sum --quiet --strict -c result-sha256.txt)
native="$root/c8-native-q-fold-build-v1"
test "$(cat "$native/driver.status")" = 0
(cd "$native" && sha256sum --quiet --strict -c result-sha256.txt)
rope_build="$root/c8-rope-native-vector-build-v5"
test "$(cat "$rope_build/driver.status")" = 0
(cd "$rope_build" && sha256sum --quiet --strict -c result-sha256.txt)
test -d "$output"
cleanup() {
    local status=$?
    for arm in paired; do
        if [[ -s "$output/$arm/container.cid" ]]; then
            docker stop --time 12 "$(cat "$output/$arm/container.cid")" >/dev/null 2>&1 || true
        fi
    done
    printf '%s\n' "$status" > "$output/exit-status"
}
trap cleanup EXIT

pad="$root/qk-prefill-probability-nz-build-v3"
pad_replay="$root/qk-prefill-probability-nz-replay-v3"
test "$(cat "$pad/exit-status")" = 0
test "$(cat "$pad_replay/exit-status")" = 0
(cd "$pad" && sha256sum --quiet --strict -c result-sha256.txt)
pad_sha=$(sha256sum "$pad/probability_nz.o" | cut -d" " -f1)
native_cube="$root/profile-32k-gate-native-cube-double-buffer-v1"
native_live="$root/profile-32k-gate-native-cube-double-buffer-live-v1"
score_int8="$root/qk-prefill-score-nd-vreq8-handoff-build-v1"
test "$(cat "$score_int8/exit-status")" = 0
printf '%s  %s\n' 4f0a482bdf26edcb3d68d21439ee0b5b24f5774b04190bde2e15a065cdfb0030 "$score_int8/probability_nz.o" | sha256sum -c --status
shared_attn="$root/qk-prefill-score-nd-shared-scale-build-v1"
shared_attn_replay="$root/qk-prefill-score-nd-shared-scale-replay-v2"
test "$(cat "$native_cube/exit-status")" = 0
test "$(cat "$native_live/exit-status")" = 0
test "$(cat "$shared_attn/exit-status")" = 0
test "$(cat "$shared_attn_replay/exit-status")" = 0
printf '%s  %s\n' e57fb9429d6ae4edf5fe82008b98a8ab250cfd18a6d3e689d7e663f1ae2a4b54 "$native_cube/gate_native_cube.o" | sha256sum -c --status
printf '%s  %s\n' 07de363cd058edaeb6a9526e476bba0a8831a9dea55d2e07a8b0002159a684b1 "$shared_attn/probability_nz.o" | sha256sum -c --status
python3 - "$native_live/report.json" "$shared_attn_replay/report.json" <<'SHARED_GATE_PROOF'
import json,sys
g,a=(json.load(open(name)) for name in sys.argv[1:])
assert g["completed"] and g["graph"] and len(g["checks"])==32
assert g["binary_sha256"]=="e57fb9429d6ae4edf5fe82008b98a8ab250cfd18a6d3e689d7e663f1ae2a4b54"
assert all(v["sorted_ids_exact"] and v["raw_int32_exact"] and v["l2"]<.01 for v in g["checks"])
assert a["completed"] and a["binary_sha256"]["scheduled"]=="07de363cd058edaeb6a9526e476bba0a8831a9dea55d2e07a8b0002159a684b1"
SHARED_GATE_PROOF
python3 - "$pad_replay/report.json" "$pad_sha" <<'PADDED_PROOF'
import json,sys
with open(sys.argv[1]) as f:
    x=json.load(f)
assert x["completed"] and x["binary_sha256"]["scheduled"]==sys.argv[2]
assert set(x["ranks"])=={"0","1"}
for y in x["ranks"].values():
    assert all(c["bitwise_all_arms"] and c["complete"]<0.01 for c in y["checks"].values())
    assert y["medians_ms"]["scheduled_runtime_update"] < y["medians_ms"]["physical_runtime_update"]
PADDED_PROOF
exec 9>"$project/logs/ascend-baselines.lock"
flock -w 1600 9
formal="$root/qk-prefill-bf16-guard52-frozen-gate"
test "$(cat "$formal/exit-status")" = 0
test -s "$formal/entry/report.json"
for device in 0 1; do
    npu-smi info -t proc-mem -i 3 -c "$device" | grep -F 'No process in device.'
done
mkdir "$output/cache"
cp -a "$integrated_result/cache/." "$output/cache/"
sha256sum "$input"/*.py "$input"/*.sh "$reference_input"/e2e_bench_common.py \
    "$attention_input"/hybrid_attention.py "$dma_source"/dma_runtime.py \
    "$metadata"/metadata_kernels.py "$clear"/meta_clear_kernels.py \
    "$gemm_base"/live_route_kernels.py > "$output/inputs.sha256"
cp -an "$validated/cache/." "$output/cache/"
if [[ -d "$root/profile-32k-c8-prefill-source-v3/paired/cache" ]]; then
    cp -an "$root/profile-32k-c8-prefill-source-v3/paired/cache/." "$output/cache/"
fi
if [[ -d "$root/qk-prefill-hybrid-native-decode-v2/cache" ]]; then
    cp -an "$root/qk-prefill-hybrid-native-decode-v2/cache/." "$output/cache/"
fi
if [[ -d "$root/qk-prefill-resident-wide-vllm-v2/cache" ]]; then
    cp -an "$root/qk-prefill-resident-wide-vllm-v2/cache/." "$output/cache/"
fi

for arm in paired; do
    arm_output="$output/$arm"
    mkdir "$arm_output"
    cp -a "$output/cache" "$arm_output/cache"
    mode=parallel4
    status=0
    timeout --kill-after=20s 1000s docker run --rm --runtime=ascend --pull=never --network none --ipc=private --shm-size=8g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name-$arm" --cidfile "$arm_output/container.cid" \
    -e ASCEND_VISIBLE_DEVICES=6,7 -e ASCEND_RT_VISIBLE_DEVICES=0,1 -e USE_FLAGGEMS=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/cache \
    -e FLAGOS_PADDED_ATTN_SHA256="$pad_sha" -v "$pad:/padded-attention:ro" -e FLAGOS_ND_SHARED_Q_SHA256=07de363cd058edaeb6a9526e476bba0a8831a9dea55d2e07a8b0002159a684b1 -v "$shared_attn:/nd-score-shared:ro" -v "$score_int8:/score-int8:ro" -e FLAGOS_VREQ8_SCORE_SHA256=4f0a482bdf26edcb3d68d21439ee0b5b24f5774b04190bde2e15a065cdfb0030 -v "$native_cube:/native-gate:ro" \
    -v "$physical:/physical:ro" -v "$base_variant:/guard52-runtime-input:ro" -v "$candidate:/candidate:ro" -v "$attention_input:/variant:ro" -v "$integrated:/integration:ro" -v "$gate_input:/gate-ab:ro" -v "$down_ab_runtime:/down-ab:ro" -v "$down_input:/down-probe:ro" \
    -e FLAGOS_QKV_SHA256=4d0c77231dc14ee3db541ead8feb61f7ff33e5d50ba03368fd2d438d70d39eb6 -v "$qkv_native:/qkv-native:ro" \
    -v "$prefill_swiglu:/prefill-swiglu-candidate:ro" -v "$prefill_fixpipe:/prefill-fixpipe:ro" -e TASK_QUEUE_ENABLE=0 -v "$aiv_out:/aiv-out:ro" -v "$native_down:/native-down:ro" -v "$swiglu:/swiglu-vec:ro" \
    -v "$root/$name/trajectory:/fixed-trajectory:ro" -v "$input:/mid-ab:ro" -v "$shared:/shared-scalar:ro" -v "$native:/native-q-fold:ro" -v "$rope_build:/relinked-rope:ro" -v "$qcast:/cast-q:ro" -v "$kwriter:/cast-kv:ro" -v "$mid:/mid-replay:ro" -v "$route_runtime:/route-ab:ro" -v "$latest_route:/latest-route-evidence:ro" \
    -v "$projection_probe_input:/proj-probe:ro" -v "$route_probe_input:/route-probe:ro" -v "$trace_code:/tracecode:ro" -v "$micro_input:/micro:ro" \
    -v "$reference_input:/reference:ro" -v "$reference_result:/reference-result:ro" -v "$gemm_base:/gemm-base:ro" \
    -v "$dma_source:/dma-source:ro" -v "$metadata:/gemm-meta:ro" -v "$clear:/gemm-clear:ro" -v "$gemm_build:/compiled:ro" -v "$gemm_build_16k:/compiled-16k:ro" -v "$gemm_build_32k:/compiled-32k:ro" -v "$gemm_column:/compiled-column:ro" -v "$residency_build:/compiled-resident:ro" -v "$half:/compiled-half:ro" -v "$old_runtime:/old-runtime:ro" -v "$wide_run:/wide-run:ro" -v "$wide_source:/wide-source:ro" -v "$logical:/logical:ro" -v "$dense:/dense:ro" -v "$scales:/value-head-scales.json:ro" -v "$project/models:/models:ro" -v "$wheel:/bundle/$(basename "$wheel"):ro" -v "$wide_descriptors:/wide-descriptors:ro" -v "$root/qk-prefill-cann-query-overlap-full-input:/serial-input:ro" -v "$ordered:/ordered:ro" -v "$epilogue_entry:/epilogue-entry:ro" -v "$full_input:/native-full:ro" -v "$ep_build:/ep-build:ro" -v "$ep_test:/ep-tested:ro" -v "$measured:/measured:ro" -v "$normalized:/normalized:ro" -v "$packed:/packed:ro" -v "$latest:/latest:ro" -v "$q_native:/q-native:ro" -v "$q_native-input:/q-native-input:ro" -v "$q_factory:/q-factory:ro" -v "$root/qk-prefill-page-kv-full-input:/joined:ro" -v "$ready:/page-ready:ro" -v "$p_layout:/p-layout:ro" -v "$scale_pair:/scale-pair:ro" -v "$causal:/causal:ro" -v "$no_cap:/no-cap:ro" -v "$no_cap-input:/cap-input:ro" -v "$scale_pair-input:/scale-pair-input:ro" -v "$root/qk-prefill-k-scale-staged:/staged:ro" -v "$root/qk-prefill-cann-vendor-full-input:/vendor-input:ro" -v "$arm_output:/result" -v "$unit:/unitflag-link:ro" -v "$variant:/precision:ro" -v "$root/qk-prefill-unitflag-half-prob-full-input:/precision-input:ro" \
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
    export PYTHONPATH="/mid-ab:/route-ab:/route-probe:/proj-probe:/down-ab:/down-probe:/gate-ab:/micro:/tracecode:/integration:/reference:/gemm-base:/dma-source:/gemm-meta:/gemm-clear:/wide-run:/wide-source:/dense:/epilogue-entry:/native-full:/wide-input/overlay:/opt/flagos-flagtree:/variant:/guard52-runtime-input:/old-runtime:/result:/writer:/pack:/vendor-q:/normalized:/latest:/q-native-input:/q-factory:/cap-input:/diag:/trace-carried:/trace-base:/scale-pair-input:/kv:/vendor-input:/kv-prepare-input:/q-quant-input:/precision-input:/prior:/wide-input:/layout:/timing:/paired-proof:/baseline:/control:/tmp/resident-entry${PYTHONPATH:+:$PYTHONPATH}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    export VLLM_HOST_IP=127.0.0.1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
    export VLLM_PLUGINS=ascend VLLM_ENGINE_ITERATION_TIMEOUT_S=300
    python3 -m pip --disable-pip-version-check install --no-deps --no-index --target /tmp/resident-entry /bundle/*.whl
    export FLAGOS_PREFILL_CHUNK=16384 FLAGOS_NATIVE_FIRST_16K=0
    export FLAGOS_TP_GATHER_SUM=1 FLAGOS_DECODE_QK_HEADS=1 FLAGOS_32K_TRACE=1
    export FLAGOS_PADDED_ATTN=1 FLAGOS_TP_AIV_DECODE_REDUCE=1
    export FLAGOS_PREFILL_CHUNK=32768
    export FLAGOS_DECODE_GATE_INDEXED=0
    case "$1" in
        control) ;;
        paired) export FLAGOS_32K_TRACE=0 ;;
        *) exit 64 ;;
    esac
    export FLAGOS_TEST_COMM_MODE="$1"
    export FLAGOS_DECODE_ARM=optimized FLAGOS_32K_C8_ARM=c8_combined FLAGOS_ROUTE_MODE="$2"
    export FLAGOS_DOWN_MODE=route_ids256 FLAGOS_DECODE_PREFIX=1 FLAGOS_DECODE_GATE_UP=1
    export FLAGOS_32K_PACK_ROWS=64 FLAGOS_32K_WARMUPS=2 FLAGOS_32K_ROUNDS=12
    export FLAGOS_32K_C8_PAGE=512 FLAGOS_32K_GATE_HALF=1
    export VLLM_CACHE_ROOT=/result/vllm-cache TORCHINDUCTOR_CACHE_DIR=/result/inductor
    ls /dev/davinci[0-9]*
    shift 2
    benchmark_status=0
    python3 -u /mid-ab/bench_c8_vllm_32k.py /result/c8-result.json || benchmark_status=$?
    if [[ "$FLAGOS_32K_TRACE" == 1 ]]; then
        python3 -u /mid-ab/export_c8_vllm_32k.py /result /result/c8-trace.json || true
    fi
    exit "$benchmark_status"
' _ "$arm" "$mode" > "$arm_output/worker.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$arm_output/arm-exit-status"
    grep -m 1 "Replaying aclgraph" "$arm_output/worker.log" > "$arm_output/aclgraph.txt" || true
    test -s "$arm_output/c8-result.json"
done
for arm in paired; do
    test "$(cat "$output/$arm/arm-exit-status")" = 0
done
