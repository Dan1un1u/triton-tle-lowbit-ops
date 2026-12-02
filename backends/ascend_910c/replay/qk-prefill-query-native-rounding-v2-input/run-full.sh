#!/usr/bin/env bash
set -euo pipefail

project=/data/flagos-qwen3-int8-2507
root=$(realpath -- "$1")
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
test -f "$project/.flagos-qwen3-int8"
name=qk-prefill-query-native-rounding-v2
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
test "$(cat "$ready/exit-status")" = 0
control="$root/qk-prefill-query-quantize-v3"
test "$(cat "$control/exit-status")" = 0
generated="$root/qk-prefill-query-division-inspection-v3"
q_baseline="$root/qk-prefill-query-input-reduction"
test "$(cat "$generated/exit-status")" = 0
test "$(cat "$q_baseline/exit-status")" = 0
sha256sum -c --status <<CHECKSUMS
076b1ec0eb928717940fec936cc8340ea423fa6a5c907835a49207eae3d079e6  $q_baseline/entry/report.json
8fe0f5acd639f5ed85780042072549a7bbd5d697c8fec723bef2a23d67e9665f  $q_baseline-input/verify_input_reduction.py
8f675a43f2c84cccd8f69ed73b71966c4efd624bfc019db01ee094179a34e175  $generated/fp16.lower.log
cbfb89af3cf5000ea153292d93be89c73c0fc0c6055fb0e3c5e7d4778d6d43c1  $generated/bf16.lower.log
96a28edb76b19ca6f148db5ae7baecffa760f29f8d277b264b7218a9954c0897  $control-input/verify_quantize.py
fde5cb5d96d6c48f229818e143a87bdbbbe8cc1cbce914fde6aca2997ac46432  $control/entry/report.json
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

timeout --kill-after=20s 900s docker run --rm --pull=never --network none --ipc=private --shm-size=8g \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$root")-$name" --cidfile "$output/container.cid" \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    "${mounts[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/result/cache \
    -v "$input:/candidate:ro" -v "$q_baseline-input:/variant:ro" -v "$generated:/allocated:ro" -v "$root/qk-prefill-page-kv-full-input:/joined:ro" -v "$ready:/page-ready:ro" -v "$root/qk-prefill-cann-vendor-full-input:/vendor-input:ro" -v "$output:/result" -v "$unit:/unitflag-link:ro" -v "$variant:/precision:ro" -v "$root/qk-prefill-unitflag-half-prob-full-input:/precision-input:ro" \
    -v "$prior-input:/prior:ro" -v "$wide-input:/wide-input:ro" -v "$root/input:/baseline:ro" \
    -v "$kv-input:/kv:ro" \
    -v "$root/headwise-pair-prefix-layout-input:/layout:ro" -v "$root/headwise-pv-half-writeback-input:/timing:ro" \
    -v "$root/headwise-pv-pairs-factored-input:/paired-proof:ro" \
    -v "$project/reports/attention-fp16-control-OjSidE:/control:ro" \
    -v "$project/reports/prefill-av-qdq-7ZZPtu/native:/fixture:ro" \
    --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH="/wide-input/overlay:/opt/flagos-flagtree:/candidate:/variant:/joined:/kv:/vendor-input:/precision-input:/prior:/wide-input:/layout:/timing:/paired-proof:/baseline:/control${PYTHONPATH:+:$PYTHONPATH}"
    sdk=/usr/local/Ascend/cann-9.0.0
    compiler="$sdk/tools/bishengir/bin/bishengir-compile"
    lib=$(PYTHONPATH=/opt/flagos-flagtree python3 -c "from triton.backends.ascend.compiler import get_libdevice; print(get_libdevice())" | tail -n 1)
    test -f "$lib"
    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
        -emit-llvm -c /candidate/native_rounding.cce -o /result/native_rounding.bc >/result/helper.build.log 2>&1
    for dtype in fp16 bf16; do
        python3 /candidate/lower_native_rounding.py "$dtype" "/allocated/$dtype.lower.log" /result
        for arm in native_rne native_clamp; do
            stem="/result/${dtype}_$arm"
            "$compiler" "$stem.mlir" --target=Ascend910_9382 \
                --enable-hfusion-compile=false --enable-hivm-compile=false \
                --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
                "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/result/native_rounding.bc \
                -o "$stem" >"$stem.build.log" 2>&1
            if grep -qi "error:" "$stem.build.log"; then cat "$stem.build.log" >&2; exit 2; fi
            test -s "$stem.o"
            sha256sum "$stem.mlir" "$stem.o"
        done
    done
    timeout --kill-after=15s 330s python3 -u /candidate/verify_native_rounding.py --output /result/entry
' > "$output/worker.log" 2>&1
