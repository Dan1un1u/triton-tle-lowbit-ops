#!/usr/bin/env bash
# One step at a time. No shared source, caches, fixed GPU or mutable image tag.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
p=research/s5000_pv
w=$(realpath "${PV_SCRATCH:?set PV_SCRATCH to an existing private scratch directory}")
export PV_SCRATCH="$w"
[[ "$w" != / && "$w" != "$PWD" && -w "$w" ]]
root=${FLAGOS_S5000_ROOT:-/data/flagos-qwen3-s5000}
stem=${PV_RUN:-}
b="$w/kernels"
e=e4-burst-eanchor-vendor-wide-join-burstks-two-fold-binary-epi-g1x0
g=fp-vendor-wide-floatpv-join-burstks-two-fold-binary
case "${PV_REV:-26}" in
    17) ;;
    26)
        e=e4-burst-eanchor-vendor-wide-join-burstks-two-fold-binary-identity-denseflags-pre4-postexp-epi-g1x0
        g=fp-vendor-wide-floatpv-join-burstks-two-fold-binary-identity-denseflags-pre4-postexp
        ;;
    *) echo 'PV_REV must be 17 or 26' >&2; exit 2 ;;
esac
et=epi14-g1x0
gt=fp14-g0x0
protect=(0 4 14 22 23 24 25)
conservative() {
    local mask
    mask=$(python3 -B "$p/protection.py")
    read -ra guarded <<<"$mask"
    [[ "${#guarded[@]}" -eq 22 ]]
}
unset S5000_ATTENTION_FROM S5000_GUARD_FROM PV_FIXTURES

board() {
    [[ ${GPU:-} =~ ^[0-7]$ ]] || { echo 'Set GPU to an idle physical card' >&2; exit 2; }
}
single() {
    board
    bash "$p/run.sh" "$GPU" "$@"
}
candidate() {
    export S5000_ATTENTION_FROM="$b/$e" S5000_GUARD_FROM="$b/$g"
}
tag() {
    [[ "$stem" =~ ^[a-z0-9][a-z0-9-]{1,24}$ ]] || { echo 'Set a unique PV_RUN prefix' >&2; exit 2; }
}
model() {
    local arm="$1" name="$2"
    shift 2
    tag
    board
    local inputs=${PV_INPUTS:-$w/empty}
    if [[ "$name" == eval-* ]]; then
        test -r "$inputs/fresh1/inputs/manifest.json" || { echo 'Set PV_INPUTS' >&2; exit 2; }
    else
        mkdir -p "$w/empty"
        inputs="$w/empty"
    fi
    python3 -B "$p/launch.py" "$stem-$name" "$GPU" "$arm" "$inputs" "$@"
    test "$(cat "$root/reports/$stem-$name/exit-status")" = 0
}
projected() {
    tag
    export PV_FIXTURES="$root/reports/$stem-study/projected"
    test -s "$PV_FIXTURES/prefill-kv32768-layer47.pt"
}
# Format ablation on top of the existing, sealed R26 pair. Do not
# change the default masks or the original evaluation commands.
i28=u8-anchor-pack4-vendor-wide-join-burstks-two-fold-binary-identity-denseflags-pre4-postexp-narrow-epi-g1x0
case "${1:-help}" in
formats-*)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    case "$1" in
    formats-build)
        bash "$p/build.sh" "$b" "$i28" "${i28/-vendor-/-}" "${i28/narrow/tight}" "${i28/narrow/peak8}" "${e/-epi-/-sum4-epi-}"
        ;;
    formats-ir)
        bash "$p/isa.sh" "$w/ir28" "$b/$i28" "$b/$e" "$b/$g"
        ;;
    formats-op)
        projected
        single compare_pv.py /work/kernels /work/tight28.json "$g" "$e" "$i28" "${i28/narrow/tight}" "${i28/narrow/peak8}" "${e/-epi-/-sum4-epi-}" --all --split --stress 12 --repeats 37
        ;;
    formats-post)
        projected
        single compare_pv.py /work/kernels /work/post28.json "$g" "$e" "$i28" --save-name "$i28" --split --repeats 51 --stress 24
        bash "$p/cpu.sh" reference.py /work/post28.tensors "$i28" --qkv --projected
        ;;
    formats-seal)
        projected
        single trial.py /work/kernels /work/i28-proof.json "${i28/-vendor-/-}" "$i28" --tail-id epi14 --stress 256 --audit --split --repeats 41 --save /work/i28-out
        bash "$p/cpu.sh" reference.py /work/i28-out "$i28"
        python3 -B "$p/seal.py" "$b/$i28" "$w/i28-proof.json" "$w/i28-out/$i28.32heads.json"
        ;;
    formats-fp8|formats-int8)
        candidate
        if [[ "$1" == formats-int8 ]]; then export S5000_ATTENTION_FROM="$b/$i28"; fi
        model w8a8 "$1" --paired --three-way --trajectory-only --scan --warmup 6 --count 37 --protect "${protect[@]}" 45
        python3 -B "$p/audit.py" "$root/reports/$stem-$1/requests.jsonl" "$w/$1.json"
        ;;
    *) exit 2 ;;
    esac
    ;;
build)
    mkdir "$b"
    bash "$p/build.sh" "$b" "$e" "${e/-vendor-/-}" "$g" "${g/-vendor-/-}" "$et" "$gt"
    ;;
test-pv)
    single trial.py /work/kernels /work/pv.json "${e/-vendor-/-}" "$e" --stress 256 --repeats 29 \
        --split --audit --tail-id epi14 --save /work/pv-out
    ;;
test-fp)
    single float_check.py "/work/kernels/$g" "/work/kernels/$gt" /work/fp.json --stress 256 \
        --repeats 23 --save /work/fp-out
    ;;
seal-pv)
    bash "$p/cpu.sh" reference.py /work/pv-out "$e"
    python3 -B "$p/seal.py" "$b/$e" "$w/pv.json" "$w/pv-out/$e.32heads.json"
    ;;
seal-fp)
    bash "$p/cpu.sh" reference.py /work/fp-out "$g"
    python3 -B "$p/fp_seal.py" "$b/$g" "$w/fp.json" "$w/fp-out/$g.32heads.json"
    ;;
op)
    single vendor_ab.py "/work/kernels/$e" /work/op.json --guard "/work/kernels/$g" \
        --repeats 41 --save /work/op-out
    bash "$p/cpu.sh" reference.py /work/op-out "$e" --qkv
    ;;
study)
    candidate
    model w8a8 study --paired --three-way --trajectory-only --scan --dev-scan "${PV_DEV_SCAN:-24}" \
        --record-projection 0 23 26 47 --after-trace --warmup 6 --count 37 --protect "${protect[@]}"
    d="$root/reports/$stem-study"
    python3 -B "$p/audit.py" "$d/requests.jsonl" "$w/study.json"
    python3 -B "$p/inspect_scan.py" "$d/requests.jsonl" "$d/scan.jsonl" "$w/study-scan.json"
    python3 -B "$p/pv_profile.py" "$d" "$w/study-trace.json"
    ;;
study-guarded)
    candidate
    conservative
    model w8a8 study-guarded --paired --three-way --trajectory-only --scan --dev-scan "${PV_DEV_SCAN:-24}" \
        --after-trace --warmup 6 --count 37 --protect "${guarded[@]}"
    d="$root/reports/$stem-study-guarded"
    python3 -B "$p/audit.py" "$d/requests.jsonl" "$w/guarded.json"
    python3 -B "$p/inspect_scan.py" "$d/requests.jsonl" "$d/scan.jsonl" "$w/guarded-scan.json"
    python3 -B "$p/pv_profile.py" "$d" "$w/guarded-trace.json"
    ;;
projected)
    projected
    single vendor_ab.py "/work/kernels/$e" /work/post.json --guard "/work/kernels/$g" \
        --projected --all --repeats 41 --save /work/post-out
    ;;
reference-post)
    projected
    bash "$p/cpu.sh" reference.py /work/post-out "$e" --qkv --projected
    bash "$p/cpu.sh" reference.py /work/post-out/writer "$e"
    bash "$p/cpu.sh" reference.py /work/post-out/writer "$g"
    bash "$p/cpu.sh" confirm_outputs.py /work/post-out /work/post.json /work/post-output.json
    ;;
capture-suite)
    projected
    single contract_suite.py capture /work/contract-suite --pv "/work/kernels/$e" --fp "/work/kernels/$g"
    ;;
reference-suite)
    projected
    bash "$p/cpu.sh" contract_suite.py cpu /work/contract-suite
    ;;
ranges)
    projected
    bash "$p/cpu.sh" range_check.py /work/range-check.json
    ;;
routes)
    projected
    single vendor_routes.py "/work/kernels/$e" /work/routes.json --reuse --repeats 57
    ;;
ir)
    bash "$p/isa.sh" "$w/ir" "$b/$e" "$b/$g"
    python3 -B "$p/pipeline_ir.py" "$w/ir" "$w/ir-order.json"
    ;;
orders)
    projected
    [[ "${PV_REV:-26}" == 26 ]]
    variants=()
    for policy in longfirst headsfirst mirrorq stripe4 stripe13; do
        variants+=("${e/-epi-/-$policy-epi-}")
    done
    bash "$p/build.sh" "$b" "${variants[@]}"
    single trial.py /work/kernels /work/sequence27-47.json "$e" "${variants[@]}" \
        --tail-id epi14 --split --stress 64 --repeats 47 --audit
    ;;
clocks)
    bash "$p/build.sh" "$w/probes" "$e-jointclock" "$e-serial-clock"
    single trace_loop.py "/work/kernels/$e" "/work/kernels/$et" /work/probes /work/ticks.json --repeats 19
    ;;
tail-cost)
    python3 -B "$p/tail_cost.py" build "$b/$et" "$w/tail-cost"
    single tail_cost.py run "/work/kernels/$e" /work/tail-cost
    ;;
control)
    model bf16 control --trajectory-only --count 24 --warmup 3
    ;;
eval-bf)
    model bf16 eval-bf --warmup 3 --count 384
    ;;
eval-w)
    model w8a8 eval-w --warmup 3 --count 384
    ;;
eval-matched)
    candidate
    model w8a8 eval-matched --warmup 3 --count 384 --matched-only --protect "${protect[@]}"
    ;;
center-op)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    projected
    single center_op.py "/work/kernels/$e" "/work/kernels/$g" /work/op29.json
    ;;
center-range)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    projected
    bash "$p/cpu.sh" center_clip.py /work/clip29.json
    single headroom.py "/work/kernels/$e" "/work/kernels/$g" /work/hr29.json
    bash "$p/cpu.sh" reference.py /work/hr29.tensors "$e" --layer 23 --v-factor 16
    ;;
capture-guards|sweep-guards)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    tag
    if [[ "$1" == capture-guards ]]; then
        candidate
        model w8a8 capture-guards --trajectory-only --scan --warmup 1 --count 1 \
            --record-projection 4 14 45 47 --adaptive --protect 4 14 45
    else
        export PV_FIXTURES="$root/reports/$stem-capture-guards/projected"
        single sensitive_v.py "/work/kernels/$e" /work/sensitive30.json
    fi
    ;;
adaptive-op)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    projected
    single adaptive_op.py "/work/kernels/$e" "/work/kernels/$g" /work/proofa30
    bash "$p/cpu.sh" reference.py /work/proofa30 "$e" --layer 0 --zero-center
    python3 -B "$p/adaptive_analysis.py" proof --folder "$w"
    ;;
eval-flex-*|flex-probe|safe-probe|eval-safe-*)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    candidate
    mask=(45)
    if [[ "$1" == *safe-* ]]; then mask=(4 14 45); fi
    args=(--adaptive --protect "${mask[@]}")
    case "$1" in
        eval-flex-audit|eval-safe-audit) args+=(--layer-audit --warmup 1 --count 384) ;;
        flex-probe|safe-probe) args+=(--trajectory-only --scan --dev-scan 12 --warmup 1 --count 1) ;;
        eval-flex-full|eval-safe-full) args+=(--warmup 3 --count 384) ;;
        eval-flex-pair) args+=(--warmup 3 --count 128 --paired-protect "${protect[@]}" 45) ;;
        eval-safe-a|eval-safe-b)
            first=0
            if [[ "$1" == eval-safe-b ]]; then first=192; fi
            args+=(--warmup 3 --first "$first" --count 192 --paired-protect "${protect[@]}" 45)
            ;;
        *) echo "Unknown step $1" >&2; exit 2 ;;
    esac
    model w8a8 "$1" "${args[@]}"
    ;;
eval-range)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    candidate
    skip=(1 2 3 5 6 7 8 9 10 11 12 13 15 16 17 18 19 20 21 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 46 47)
    model w8a8 eval-range --warmup 1 --count 384 --common-layers --range-study --protect "${skip[@]}"
    ;;
eval-sensitive)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    candidate
    skip=(1 2 3 5 6 7 8 9 10 11 12 13 15 16 17 18 19 20 21 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47)
    model w8a8 eval-sensitive --warmup 1 --count 384 --common-layers --center-study --protect "${skip[@]}"
    ;;
eval-center)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    candidate
    model w8a8 eval-center --warmup 1 --count 384 --common-layers --center-study --protect "${protect[@]}"
    ;;
eval-v-pair)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    candidate
    python3 -B "$p/center_analysis.py" check --folder "$w"
    model w8a8 eval-v-pair --warmup 3 --count 64 --range-pair \
        --protect 0 4 14 22 24 25 45 --paired-protect "${protect[@]}" 45
    ;;
eval-eight)
    [[ ${PV_REV:-26} == 26 ]] || exit 2
    candidate
    model w8a8 eval-eight --warmup 3 --count 384 --protect "${protect[@]}" 45
    ;;
eval-common)
    candidate
    model w8a8 eval-common --warmup 1 --count 384 --common-layers --protect "${protect[@]}"
    python3 -B "$p/one_compare.py" "$root/reports/$stem-eval-common/requests.jsonl" "$w/common.json"
    ;;
eval-layers)
    candidate
    conservative
    model w8a8 eval-layers --warmup 1 --count 384 --layer-audit --protect "${protect[@]}" --paired-protect "${guarded[@]}"
    d="$root/reports/$stem-eval-layers"
    python3 -B "$p/layer_audit.py" "$d/requests.jsonl" "$d/guarded.jsonl" "$w/layers.json"
    ;;
eval-pair)
    candidate
    conservative
    model w8a8 eval-pv --warmup 3 --count 384 --protect "${protect[@]}" --paired-protect "${guarded[@]}"
    ;;
eval-pv)
    candidate
    model w8a8 eval-pv --warmup 3 --count 384 --protect "${protect[@]}"
    ;;
stats)
    tag
    d="$root/reports/$stem-eval"
    extra=()
    if test -f "$d-pv/guarded.jsonl"; then
        extra+=(--guarded "$d-pv/guarded.jsonl")
    fi
    if test -f "$d-matched/requests.jsonl"; then
        extra+=(--matched "$d-matched/requests.jsonl")
    fi
    python3 -B "$p/stats.py" "${extra[@]}" --bf16 "$d-bf/requests.jsonl" --frozen "$d-w/requests.jsonl" \
        --pv "$d-pv/requests.jsonl" --out "$w/stage.json"
    ;;
*)
    echo 'build | test-pv | test-fp | seal-pv | seal-fp | op | study | study-guarded | projected | reference-post | capture-suite | reference-suite | ranges | routes | ir | orders | clocks | tail-cost | control | eval-bf | eval-w | eval-matched | center-op | center-range | capture-guards | sweep-guards | adaptive-op | eval-{flex,safe}-{audit,full} | {flex,safe}-probe | eval-flex-pair | eval-safe-{a,b} | eval-range | eval-sensitive | eval-center | eval-v-pair | eval-eight | eval-common | eval-layers | eval-pair | eval-pv | stats | formats-{build,ir,op,post,seal,fp8,int8}'
    exit 2
esac
