#!/usr/bin/env bash
# R44 research recipe. One subcommand at a time, always in private scratch.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
export FLAGOS_S5000_ROOT=${FLAGOS_S5000_ROOT:-/data/flagos-qwen3-s5000}
p=research/s5000_pv
root=$FLAGOS_S5000_ROOT
w=$(realpath -e "${PV_SCRATCH:?create private PV_SCRATCH first}")
[[ -d "$w" && -w "$w" && "$w" != / && "$w" != "$PWD" && "$w" != "$root" ]]
export PV_SCRATCH="$w"
b="$w/kernels"
prefix=${PV_RUN:?use your own unique PV_RUN}
[[ "$prefix" =~ ^[a-z0-9][a-z0-9-]{1,22}$ ]] || exit 2
unset S5000_PREFIX_CHECK S5000_ATTENTION_FROM S5000_GUARD_FROM S5000_WRITER_FROM S5000_PREVIOUS_FROM S5000_PREVIOUS_GUARD
# Production libraries, explicit-sync siblings are obtained by dropping "vendor".
old=e4-burst-eanchor-vendor-wide-join-burstks-two-fold-binary-identity-denseflags-pre4-postexp-epi-g1x0
oldg=fp-vendor-wide-floatpv-join-burstks-two-fold-binary-identity-denseflags-pre4-postexp
h=e4-burst-eanchor-vendor-wide-join-burstks-two-fold-binary-identity-denseflags-pre4-postexp-pad10w2-pvec-k3-v3-twin-bypass-epi-g1x0
g=fp-vendor-wide-floatpv-join-burstks-two-fold-binary-identity-denseflags-pre4-postexp-pad10w2-twin-bypass
double=${h/-k3-v3-/-}
writer=lane-const-split4-noedge-sub16
# Generated samples are kept in the personal report directory, never in Git.
report="$root/reports/$prefix"
export PV_FIXTURES=${PV_FIXTURES:-$report-capture/projected}
guard_samples=${PV_GUARD_FIXTURES:-$report-capture-guard/projected}
qa_samples=${PV_QA_FIXTURES:-$report-capture-qa/projected}
board() {
    [[ "${GPU:-}" =~ ^[0-7]$ ]] || { echo 'Choose an idle S5000 first' >&2; exit 2; }
    # Immediately after a container exits, utilization may be from the
    # previous sampling interval. Never wait on a device with memory in use.
    local line trial
    for trial in {0..8}; do
        line=$(mthreads-gmi -i "$GPU" -cf | grep -E "^$GPU[[:space:]]+MTT S5000") || exit 75
        if grep -Eq '[|]0%[[:space:]]+0MiB' <<<"$line"; then
            echo "$line"
            return 0
        fi
        if ! grep -Eq '[|][0-9]+%[[:space:]]+0MiB' <<<"$line" || [[ $trial == 8 ]]; then
            echo "Refusing to use a busy or unknown device. $line" >&2
            exit 75
        fi
        sleep 2
    done
}
single() {
    board
    bash "$p/run.sh" "$GPU" "$@"
}
cpu() {
    bash "$p/cpu.sh" "$@"
}
new() {
    export S5000_ATTENTION_FROM="$b/$h" S5000_GUARD_FROM="$b/$g"
    export S5000_WRITER_FROM="$w/writer/$writer"
}
launch() {
    local name=$1 arm=$2
    shift 2
    board
    local inputs=${PV_INPUTS:-$w/empty}
    if [[ "$*" == *--trajectory-only* ]]; then
        inputs="$w/empty"
        mkdir -p "$inputs"
    else
        test -s "$inputs/fresh1/inputs/manifest.json" || { echo 'Set PV_INPUTS to the task pack' >&2; exit 2; }
    fi
    test ! -e "$report-$name" || { echo "$report-$name exists" >&2; exit 2; }
    python3 -B "$p/launch.py" "$prefix-$name" "$GPU" "$arm" "$inputs" "$@"
    test "$(cat "$report-$name/exit-status")" = 0
}
proof() {
    local what=$1 v=$2 tail=$3
    if [[ "$tail" == fp* ]]; then
        single float_check.py "/work/kernels/$v" "/work/kernels/$tail-g0x0" "/work/$what.json" \
            --stress 256 --repeats 39 --save "/work/$what-out"
    else
        single trial.py /work/kernels "/work/$what.json" "${v/-vendor-/-}" "$v" --tail-id "$tail" \
            --stress 1024 --audit --split --repeats 39 --save "/work/$what-out"
    fi
}
certify() {
    local what=$1 v=$2 tool=$3
    cpu reference.py "/work/$what-out" "$v"
    python3 -B "$p/$tool.py" "$b/$v" "$w/$what.json" "$w/$what-out/$v.32heads.json"
}
measure() {
    local what=$1 prior=$2
    shift 2
    single vendor_ab.py "/work/kernels/$h" "/work/$what.json" --guard "/work/kernels/$g" \
        --projected --writer "/work/writer/$writer" --previous "/work/kernels/$prior" \
        --repeats 67 --all --save "/work/$what-out" "$@"
}
# Compact evidence suitable for offline checks. Never package prompts or activations.
pack() {
    gzip -nc -8 "$report-$1/${2:-requests}.jsonl" >"$w/${3:-$1}.jsonl.gz"
}
verify() {
    python3 -B "$p/proof_chain.py" "$w/$1.json" "$w/verified-$2.json" --ir "$w/ir.json" "${@:3}"
}
common=(--adaptive --protect 4 14 45)
case "${1:-help}" in
    build)
        test ! -e "$b"
        bash "$p/build.sh" "$b" "$old" "${old/-vendor-/-}" "$oldg" "${oldg/-vendor-/-}" epi14-g1x0 fp14-g0x0 \
            "$h" "${h/-vendor-/-}" "$g" "${g/-vendor-/-}" epi67-g1x0 fp67-g0x0 "$double" "${double/-vendor-/-}"
        python3 -B "$p/ingress.py" "$w/writer" "$writer"
        ;;
    ir)
        bash "$p/isa.sh" "$w/ir" "$b/$h" "$b/$g" "$b/$double"
        python3 -B "$p/pipeline_ir.py" "$w/ir" "$w/ir.json"
        ;;
    test-old|test-old-fp)
        # Bootstrap the legacy control before personal projection collection.
        unset PV_FIXTURES
        if [[ "$1" == test-old ]]; then proof old "$old" epi14; else proof old-fp "$oldg" fp14; fi
        ;;
    seal-old)
        unset PV_FIXTURES
        certify old "$old" seal
        certify old-fp "$oldg" fp_seal
        ;;
    capture|capture-guard|capture-qa)
        export S5000_ATTENTION_FROM="$b/$old" S5000_GUARD_FROM="$b/$oldg"
        layers=(4 14 45 47)
        opts=(--trajectory-only --scan)
        if [[ "$1" == capture ]]; then layers=(0 23 26 47); fi
        if [[ "$1" == capture-qa ]]; then opts=(--project-first-task --first 131); fi
        launch "$1" w8a8 "${common[@]}" --warmup 1 --count 1 --record-projection "${layers[@]}" "${opts[@]}"
        ;;
    capture-all)
        new
        test -r "$w/op.json"
        launch capture-all w8a8 "${common[@]}" --warmup 1 --count 1 --record-projection {0..47} --trajectory-only --scan
        ;;
    test-pv) proof pv "$h" epi67 ;;
    test-fp) proof fp "$g" fp67 ;;
    test-double) proof double "$double" epi67 ;;
    seal)
        certify pv "$h" seal
        certify fp "$g" fp_seal
        certify double "$double" seal
        ;;
    writer-main|writer-guard|writer-qa)
        layers=(4 14 45 47)
        case "$1" in
            writer-main) layers=(0 23 26 47) ;;
            writer-guard) export PV_FIXTURES="$guard_samples" ;;
            writer-qa) export PV_FIXTURES="$qa_samples" ;;
        esac
        opts=()
        for layer in "${layers[@]}"; do
            for length in 8192 16384 24576 32768; do opts+=(--case "${layer}x${length}"); done
        done
        single ingress_check.py /work/writer "/work/$1.json" "$writer" --checks 4 --repeats 57 "${opts[@]}"
        ;;
    writer-seal)
        python3 -B "$p/ingress_seal.py" "$w/writer/$writer" "$w"/writer-{main,guard,qa}.json
        ;;
    op) measure op "$old" ;;
    op-double) measure op-double "$double" --same-writer ;;
    op-trace) h="$double"; measure op-trace "$old" ;;
    routes|routes-legacy)
        if [[ "$1" == routes-legacy ]]; then
            single vendor_routes.py "/work/kernels/$h" /work/routes-legacy.json --reuse --repeats 85
        else
            single vendor_routes.py "/work/kernels/$h" /work/routes.json --reuse --audit-writer --repeats 108
            python3 -B "$p/operator56.py" "$w/routes.json" "$w/routes-summary.json"
        fi
        ;;
    routes-all|routes-all-old|rounding|division|division-image)
        export PV_FIXTURES=${PV_ALL_FIXTURES:-$report-capture-all/projected}
        case "$1" in
            routes-all) single layers66.py "/work/kernels/$h" "/work/kernels/$g" /work/layers68.json ;;
            routes-all-old) single layers66.py "/work/kernels/$h" "/work/kernels/$g" /work/layers66.json --legacy ;;
            rounding) single round68.py /work/round68.json --folder /work/post67 ;;
            division) single round69.py /work/round69.json ;;
            division-image) single round69.py /work/round69-image.json --image ;;
        esac
        ;;
    boundary-all|boundary-cpu|boundary-stripe|boundary-merge)
        export PV_FIXTURES=${PV_ALL_FIXTURES:-$report-capture-all/projected}
        case "$1" in
            boundary-all)
                single post67.py /work/post67 "/work/kernels/$h" "/work/kernels/$g" "/work/writer/$writer"
                ;;
            boundary-cpu) cpu cpu67.py /work/post67 ;;
            boundary-stripe) cpu cpu67.py /work/post67 --stripe "$2" ;;
            boundary-merge) python3 -B "$p/cpu67.py" "$w/post67" --merge ;;
        esac
        ;;
    routes-all-check|routes-all-old-check)
        stage=68
        opts=()
        if [[ "$1" == routes-all-old-check ]]; then
            stage=66
            opts=(--cpu "$w/post67/post-reference.json")
        fi
        python3 -B "$p/layerstat66.py" "$w/layers$stage.json" "$w/suite-all/reference-suite.json" \
            "$w/suite-budget/reference-suite.json" "$w/post67/capture.json" \
            "$w/layerstat$stage.json" "${opts[@]}"
        ;;
    reference)
        cpu reference.py /work/op-out "$h" --qkv --projected
        cpu reference.py /work/op-out/writer "$h"
        cpu reference.py /work/op-out/writer "$g"
        cpu confirm_outputs.py /work/op-out /work/op.json /work/op-output.json
        ;;
    suite) single contract_suite.py capture /work/suite --pv "/work/kernels/$h" --fp "/work/kernels/$g" --adaptive ;;
    suite-cpu)
        cpu contract_suite.py cpu /work/suite
        python3 -B "$p/contract_suite.py" verify "$w/suite/reference-suite.json"
        ;;
    suite-budget|suite-budget-cpu|budget-stripe|budget-merge)
        export PV_FIXTURES=${PV_ALL_FIXTURES:-$report-capture-all/projected}
        test "$(find "$PV_FIXTURES" -name 'prefill-kv*.pt' -type f | wc -l)" -eq 192
        case "$1" in
            suite-budget)
                single contract_suite.py capture /work/suite-budget --pv "/work/kernels/$h" --fp "/work/kernels/$g" \
                    --adaptive --all-layers --prefix-budget
                ;;
            suite-budget-cpu)
                cpu contract_suite.py cpu /work/suite-budget
                python3 -B "$p/contract_suite.py" verify "$w/suite-budget/reference-suite.json"
                ;;
            budget-stripe)
                [[ "${2:-}" =~ ^[0123]$ ]] || exit 2
                cpu contract_suite.py cpu /work/suite-budget --stripe "$2"
                ;;
            budget-merge)
                python3 -B "$p/contract_suite.py" cpu "$w/suite-budget" --merge
                python3 -B "$p/contract_suite.py" verify "$w/suite-budget/reference-suite.json"
                ;;
        esac
        ;;
    suite-all|suite-all-cpu|suite-stripe|suite-merge)
        export PV_FIXTURES=${PV_ALL_FIXTURES:-$report-capture-all/projected}
        test "$(find "$PV_FIXTURES" -name 'prefill-kv*.pt' -type f | wc -l)" -eq 192
        case "$1" in
            suite-all)
                single contract_suite.py capture /work/suite-all --pv "/work/kernels/$h" --fp "/work/kernels/$g" --adaptive --all-layers
                ;;
            suite-all-cpu)
                cpu contract_suite.py cpu /work/suite-all
                python3 -B "$p/contract_suite.py" verify "$w/suite-all/reference-suite.json"
                ;;
            suite-stripe)
                [[ "${2:-}" =~ ^[0123]$ ]] || exit 2
                cpu contract_suite.py cpu /work/suite-all --stripe "$2"
                ;;
            suite-merge)
                python3 -B "$p/contract_suite.py" cpu "$w/suite-all" --merge
                python3 -B "$p/contract_suite.py" verify "$w/suite-all/reference-suite.json"
                ;;
        esac
        ;;
    clocks-build)
        test ! -e "$w/diagnostics"
        bash "$p/build.sh" "$w/diagnostics" "$h-diagwatch" "$h-diagdrain" "$g-diagwatch" "$g-diagdrain"
        ;;
    clocks) single clock_pairs47.py "/work/kernels/$h" "/work/kernels/$g" /work/ticks.json /work/diagnostics ;;
    staging) single stage49.py "/work/kernels/$h" /work/staging.json ;;
    phase-screen)
        export PV_FIXTURES=${PV_ALL_FIXTURES:-$report-capture-all/projected}
        cpu phase59.py /work/phase59.json
        cpu moments60.py /work/phase60.jsonl
        gzip -nc -8 "$w/phase60.jsonl" > "$w/phase60.jsonl.gz"
        python3 -B "$p/summarize60.py" "$w/moments60.json" --data "$w"
        ;;
    stress|budget-capture|budget-cpu|budget-screen)
        export PV_FIXTURES=${PV_ALL_FIXTURES:-$report-capture-all/projected}
        case "$1" in
            stress) single stress52.py "/work/kernels/$h" "/work/kernels/$double" "/work/kernels/$g" /work/stress.json ;;
            budget-capture) single check_prefix51.py "/work/kernels/$h" /work/budget ;;
            budget-cpu) cpu prefix_cpu51.py /work/budget ;;
            budget-screen) cpu envelope51.py /work/exponents.json ;;
        esac
        ;;
    op-budget) measure op-budget "$h" --same-writer --prefix-budget ;;
    budget-reference) cpu reference.py /work/op-budget-out/writer "$h" --prefix-budget ;;
    slope-build)
        variants=()
        for probe in diagtwoq diagtwov diagthreev diagnopv; do
            variants+=("${double/-epi-/-$probe-epi-}" "${h/-epi-/-$probe-epi-}" "$g-$probe")
        done
        for variant in "${variants[@]}"; do test ! -e "$b/$variant"; done
        bash "$p/build.sh" "$b" "${variants[@]}"
        ;;
    slope)
        single slope42.py "/work/kernels/$double" "/work/kernels/$g" /work/slope.json \
            --triple "/work/kernels/$h" --reps 75 --case 47x32768 --case 26x24576 --case 26x16384 --case 26x32768
        ;;
    fixed-scan)
        new
        test -r "$w/op.json"
        launch fixed-scan w8a8 --warmup 1 --count 1 --first "${2:-212}" --repeat-probe 30 --watch-layer "${3:-16}" "${common[@]}"
        pack fixed-scan diagnostic fixed-scan
        ;;
    counters|counters-suffix|counters-double|counters-double-suffix)
        board
        phase=history
        if [[ "$1" == *-suffix ]]; then phase=suffix; fi
        if [[ "$1" == counters-double* ]]; then
            main="$double"; pm=pm63
        else
            main="$h"; pm=pm44
        fi
        bash "$p/profile31.sh" "$GPU" "$pm-$phase" "$main" "$g" "$phase"
        ;;
    twin-check)
        new
        test -r "$w/op-double.json"
        export S5000_PREVIOUS_FROM="$b/$double" S5000_PREVIOUS_GUARD="$b/$g"
        launch "$1" w8a8 --warmup 4 --count 384 --crossover pair "${common[@]}" --same-writer --twin61
        pack "$1"; pack "$1" previous "$1-previous"
        verify op-double "$1" "$w/$1.jsonl.gz" "$w/$1-previous.jsonl.gz"
        ;;
    smoke|formal|same-buffer|stress-request|budget-run|steps-baseline|steps-double)
        new
        n=384; warm=6; opts=(); data=op
        export S5000_PREVIOUS_FROM="$b/$old" S5000_PREVIOUS_GUARD="$b/$oldg"
        if [[ "$1" == smoke ]]; then n=6; warm=3; opts=(--trajectory-only); fi
        if [[ "$1" == same-buffer || "$1" == stress-request || "$1" == steps-double ]]; then
            data=op-double
            export S5000_PREVIOUS_FROM="$b/$double" S5000_PREVIOUS_GUARD="$b/$g"
            opts=(--same-writer)
        fi
        if [[ "$1" == stress-request ]]; then n=18; opts+=(--repeat-input --first 324); fi
        if [[ "$1" == steps-* ]]; then n=96; opts+=(--step-audit); fi
        if [[ "$1" == budget-run ]]; then
            export S5000_PREVIOUS_FROM="$b/$h" S5000_PREVIOUS_GUARD="$b/$g" S5000_PREFIX_CHECK="$w/budget"
            data=op-budget
            opts=(--same-writer --prefix-budget)
        fi
        test -r "$w/$data.json"
        launch "$1" w8a8 --warmup "$warm" --count "$n" --crossover triple "${common[@]}" "${opts[@]}"
        pack "$1"; pack "$1" previous "$1-previous"; pack "$1" matched "$1-matched"
        verify "$data" "$1" "$w/$1.jsonl.gz" "$w/$1-previous.jsonl.gz" "$w/$1-matched.jsonl.gz"
        if [[ "$1" == steps-* ]]; then
            python3 -B "$p/transition65.py" "$w/$1.jsonl.gz" "$w/$1-previous.jsonl.gz" \
                "$w/$1-matched.jsonl.gz" "$w/$prefix-$1-monitor" "$w/$1.json"
        fi
        ;;
    start-extra)
        new
        test -r "$w/op.json"
        export S5000_PREVIOUS_FROM="$b/$old" S5000_PREVIOUS_GUARD="$b/$oldg"
        launch "$1" w8a8 --warmup 6 --count 832 --crossover pair --extended44 "${common[@]}"
        pack "$1"; pack "$1" previous "$1-previous"
        verify op "$1" "$w/$1.jsonl.gz" "$w/$1-previous.jsonl.gz"
        python3 -B "$p/stage35.py" "$w/$1-summary.json" "previous=$w/$1-previous.jsonl.gz" \
            "candidate=$w/$1.jsonl.gz" --section extended44
        ;;
    budget-lookup)
        # Use a separate R51-only engine after the existing three-arm control
        # has finished. Never reuse samples from an interrupted session.
        new
        for input in op op-budget; do
            python3 -B -c 'import json,sys
assert __debug__ and str(json.load(open(sys.argv[1]))["gpu"])==sys.argv[2]' "$w/$input.json" "${GPU:?}"
        done
        test -s "$w/retrieve-new.json"
        export S5000_PREFIX_CHECK="$w/budget"
        launch "$1" w8a8 --warmup 6 --count 768 --prefix-budget --retrieval-r51-only \
            --retrieval57 fresh "${common[@]}"
        pack "$1"
        python3 -B "$p/single83.py" "$w/$1.json" --single "$w/$1.jsonl.gz" --calibrated "$w/op-budget.json" \
            --controls "$w/retrieve-new.jsonl.gz" "$w/retrieve-new-frozen.jsonl.gz" "$w/retrieve-new-matched.jsonl.gz" \
            --op "$w/op.json" --ir "$w/ir.json"
        ;;
    budget-extra)
        new
        test -r "$w/op-budget.json"
        export S5000_PREVIOUS_FROM="$b/$h" S5000_PREVIOUS_GUARD="$b/$g" S5000_PREFIX_CHECK="$w/budget"
        opts=(--same-writer --prefix-budget --budget-validation)
        launch "$1" w8a8 --warmup 6 --count 832 --crossover pair --extended44 "${common[@]}" "${opts[@]}"
        pack "$1"; pack "$1" previous "$1-previous"
        verify op-budget "$1" "$w/$1.jsonl.gz" "$w/$1-previous.jsonl.gz"
        python3 -B "$p/stage35.py" "$w/$1-summary.json" "bf16=$w/extra-bf16.jsonl.gz" \
            "frozen=$w/extra-frozen.jsonl.gz" "r44=$w/$1-previous.jsonl.gz" "budget=$w/$1.jsonl.gz" --section extended44
        ;;
    summarize-budget)
        python3 -B "$p/stage35.py" "$w/budget-summary.json" "r44=$w/budget-run-previous.jsonl.gz" \
            "matched=$w/budget-run-matched.jsonl.gz" "budget=$w/budget-run.jsonl.gz"
        ;;
    query-guard)
        new
        test -r "$w/op.json"
        launch "$1" w8a8 --warmup 6 --count 192 --retrieval57 recheck --query62 "${common[@]}"
        pack "$1"; pack "$1" candidate "$1-candidate"; pack "$1" q8192 "$1-q8192"
        python3 -B "$p/score57.py" "$w/$1.json" "$w/op.json" "$w/ir.json" \
            "$w/$1.jsonl.gz" "$w/$1-candidate.jsonl.gz" "$w/$1-q8192.jsonl.gz"
        ;;
    retrieve-old|retrieve-new)
        new
        group=recheck
        n=192
        if [[ "$1" == retrieve-new ]]; then group=fresh; n=768; fi
        launch "$1" w8a8 --warmup 6 --count "$n" --retrieval57 "$group" "${common[@]}"
        pack "$1"; pack "$1" frozen "$1-frozen"; pack "$1" matched "$1-matched"
        python3 -B "$p/score57.py" "$w/$1.json" "$w/op.json" "$w/ir.json" \
            "$w/$1.jsonl.gz" "$w/$1-frozen.jsonl.gz" "$w/$1-matched.jsonl.gz"
        ;;
    joint-first|joint-rest)
        new
        export S5000_PREFIX_CHECK="$w/budget"
        opts=()
        if [[ "$1" == joint-rest ]]; then opts=(--audit-rest); fi
        launch "$1" w8a8 --warmup 2 --count 384 --layer-audit --joint-scan "${opts[@]}" "${common[@]}"
        pack "$1"
        if [[ "$1" == joint-rest ]]; then
            python3 -B "$p/joint56.py" "$w/joint.json" "$w/op.json" "$w/ir.json" \
                "$w/joint-first.jsonl.gz" "$w/joint-rest.jsonl.gz" --calibration "$w/budget"
        fi
        ;;
    steps)
        new
        test -r "$w/op.json"
        launch steps w8a8 --warmup 4 --count 64 --frozen-pair --step-audit "${common[@]}"
        pack steps; pack steps frozen steps-frozen
        verify op steps "$w/steps.jsonl.gz" "$w/steps-frozen.jsonl.gz"
        python3 -B "$p/steps55.py" "$w/steps.jsonl.gz" "$w/steps-frozen.jsonl.gz" "$w/$prefix-steps-monitor" "$w/steps.json"
        ;;
    frozen-pair)
        new
        test -r "$w/op.json"
        launch paired w8a8 --warmup 6 --count 384 --frozen-pair "${common[@]}"
        pack paired; pack paired frozen paired-frozen
        verify op paired "$w/paired.jsonl.gz" "$w/paired-frozen.jsonl.gz"
        python3 -B "$p/stage35.py" "$w/paired-summary.json" "frozen=$w/paired-frozen.jsonl.gz" "candidate=$w/paired.jsonl.gz"
        ;;
    trace|trace-triple)
        new
        data=op
        if [[ "$1" == trace ]]; then
            export S5000_ATTENTION_FROM="$b/$double"
            data=op-trace
        fi
        test -r "$w/$data.json"
        launch "$1" w8a8 --warmup 4 --count 18 --matched-pair --trajectory-only --after-trace "${common[@]}"
        pack "$1"; pack "$1" matched "$1-matched"
        verify "$data" "$1" "$w/$1.jsonl.gz" "$w/$1-matched.jsonl.gz"
        python3 -B "$p/stage35.py" "$w/$1-summary.json" "matched=$w/$1-matched.jsonl.gz" \
            "candidate=$w/$1.jsonl.gz" --section trajectory
        python3 -B "$p/pv_profile.py" "$report-$1" "$w/$1-fp8.json"
        python3 -B "$p/pv_profile.py" "$report-$1/matched" "$w/$1-fp16.json"
        ;;
    compat-quality)
        # Compatibility evidence only. Never accept as a native arm or speed baseline.
        launch "$1" compat-int8 --warmup 4 --count 384
        pack "$1"
        ;;
    native-check)
        # A capability probe, never a scored run. Only /models is mounted.
        board
        python3 -B "$p/native85.py" "$GPU" "$w"
        ;;
    native-published)
        # Distinct published digest. Never pull from or overwrite the local tag.
        board
        python3 -B "$p/published85.py" "$GPU" "$w"
        ;;
    native-driver-check)
        # Optional import diagnosis. No host changes, no reported accuracy.
        board
        python3 -B "$p/published85.py" "$GPU" "$w" --compare-driver
        ;;
    fp16-pv)
        # Independent fallback. No FP8 proofs, DSOs or calibration, not even on warm-up.
        test -s "$w/op.json" && test -s "$w/ir.json" || exit 2
        export S5000_GUARD_FROM="$b/$g" S5000_WRITER_FROM="$w/writer/$writer"
        launch "$1" w8a8 --warmup 4 --count 384 --matched-only
        pack "$1"
        verify op "$1" "$w/$1.jsonl.gz"
        ;;
    bf16|frozen|extra-bf16|extra-frozen|extra-pv|standalone)
        n=384; arm=w8a8; opts=()
        if [[ "$1" == extra-* ]]; then n=832; opts=(--extended44); fi
        if [[ "$1" == *bf16 ]]; then arm=bf16; fi
        if [[ "$1" == extra-pv || "$1" == standalone ]]; then
            test -s "$w/op.json" && test -s "$w/ir.json" || exit 2
            new; opts+=("${common[@]}")
        fi
        warm=4
        if [[ "$1" == extra-* ]]; then warm=6; fi
        launch "$1" "$arm" --warmup "$warm" --count "$n" "${opts[@]}"
        pack "$1"
        if [[ "$1" == extra-pv || "$1" == standalone ]]; then verify op "$1" "$w/$1.jsonl.gz"; fi
        ;;
    bracket-start|bracket-current|bracket-finish)
        # Three single-configuration engines. All three carry the sole-slot
        # label "candidate", so compare actual build identities, not labels.
        test -s "$w/op.json" && test -s "$w/ir.json" && test -s "$w/formal-previous.jsonl.gz" || exit 2
        if [[ "$1" == bracket-current ]]; then test -s "$w/bracket-start.jsonl.gz"; fi
        if [[ "$1" == bracket-finish ]]; then test -s "$w/bracket-current.jsonl.gz"; fi
        python3 -B -c 'import json,sys
assert __debug__ and str(json.load(open(sys.argv[1]))["gpu"])==sys.argv[2]' "$w/op.json" "${GPU:?}"
        if [[ "$1" == bracket-current ]]; then
            new
        else
            export S5000_ATTENTION_FROM="$b/$old" S5000_GUARD_FROM="$b/$oldg"
        fi
        launch "$1" w8a8 --warmup 4 --count 384 "${common[@]}"
        pack "$1"
        ;;
    summarize-bracket)
        verify op formal "$w/formal.jsonl.gz" "$w/formal-previous.jsonl.gz" "$w/formal-matched.jsonl.gz"
        python3 -B "$p/isolate82.py" "$w/bracket-start.jsonl.gz" "$w/bracket-current.jsonl.gz" \
            "$w/bracket-finish.jsonl.gz" "$w/op.json" "$w/ir.json" "$w/formal-previous.jsonl.gz" \
            "$w/verified-bracket.json"
        ;;
    summarize-independent)
        # Run summarize-standalone first, then fp16-pv on the same board.
        python3 -B "$p/close85.py" "$w" --save
        ;;
    summarize-compat)
        # The compatible route is excluded from the speed table.
        python3 -B "$p/quality85.py" "$w/compat-quality.jsonl.gz" "$w/bf16.jsonl.gz" \
            "$w/frozen.jsonl.gz" "$w/standalone.jsonl.gz" "$w/quality85.json"
        ;;
    summarize-standalone)
        verify op standalone "$w/standalone.jsonl.gz"
        python3 -B "$p/stage35.py" "$w/standalone-summary.json" "bf16=$w/bf16.jsonl.gz" \
            "frozen=$w/frozen.jsonl.gz" "candidate=$w/standalone.jsonl.gz"
        ;;
    audit-extra)
        new
        test -r "$w/op.json"
        launch audit-extra w8a8 --extended44 --layer-audit --warmup 2 --count 832 "${common[@]}"
        pack audit-extra
        verify op audit-extra --scan "$w/audit-extra.jsonl.gz"
        ;;
    alerts-check)
        verify op alerts --scan "$w/alerts-first.jsonl.gz" "$w/alerts-rest.jsonl.gz"
        ;;
    alerts-first|alerts-rest|alerts-control)
        new
        test -s "$w/op.json" && test -s "$w/ir.json" || exit 2
        opts=()
        if [[ "$1" != alerts-first ]]; then opts+=(--audit-rest); fi
        if [[ "$1" == alerts-control ]]; then opts+=(--alert-control); fi
        launch "$1" w8a8 --layer-audit --alert-scan --warmup 2 --count 384 "${common[@]}" "${opts[@]}"
        pack "$1"
        python3 -B "$p/alert_check85.py" verify "$w" "$1"
        ;;
    alerts-first-cpu|alerts-rest-cpu|alerts-control-cpu)
        # Works on captured events even after a nonfinite value stopped the scan.
        folder="$report-${1%-cpu}/alerts85"
        test -d "$folder"
        PV_SCRATCH="$folder" bash "$p/cpu.sh" alert_check85.py cpu /work "$h" "$g"
        ;;
    witness-short|witness-rest)
        new
        test -s "$w/op.json"
        opts=()
        if [[ "$1" == witness-short ]]; then opts=(--witness-only); fi
        launch "$1" w8a8 --layer-audit --audit-rest --warmup 2 --count 384 "${common[@]}" \
            --audit-witness 212 16 "${opts[@]}"
        pack "$1"
        ;;
    witness-short-check|witness-rest-check)
        name=${1%-check}
        args=()
        if [[ -s "$w/audit-rest.jsonl.gz" ]]; then args=(--prior "$w/audit-rest.jsonl.gz"); fi
        folder="$report-$name/witness73"
        test -s "$folder/record.json"
        if [[ ! -e "$folder/cpu.json" ]]; then
            PV_SCRATCH="$folder" bash "$p/cpu.sh" witness73.py "$h" "$g"
        fi
        python3 -B "$p/witness_summary73.py" "$w/$name.jsonl.gz" "$folder/cpu.json" \
            "$w/op.json" "$w/ir.json" "$w/verified-$name.json" "${args[@]}"
        ;;
    audit-first|audit-rest)
        new
        opts=()
        if [[ "$1" == audit-rest ]]; then opts=(--audit-rest); fi
        launch "$1" w8a8 --layer-audit --warmup 2 --count 384 "${common[@]}" "${opts[@]}"
        pack "$1"
        if [[ -s "$w/audit-first.jsonl.gz" && -s "$w/audit-rest.jsonl.gz" ]]; then
            verify op audit --scan "$w/audit-first.jsonl.gz" "$w/audit-rest.jsonl.gz"
        fi
        ;;
    summarize)
        python3 -B "$p/stage35.py" "$w/formal-summary.json" "bf16=$w/bf16.jsonl.gz" "frozen=$w/frozen.jsonl.gz" \
            "previous=$w/formal-previous.jsonl.gz" "matched=$w/formal-matched.jsonl.gz" "candidate=$w/formal.jsonl.gz"
        ;;
    summarize-buffer)
        python3 -B "$p/stage35.py" "$w/buffer-summary.json" "matched=$w/same-buffer-matched.jsonl.gz" \
            "double=$w/same-buffer-previous.jsonl.gz" "candidate=$w/same-buffer.jsonl.gz"
        ;;
    summarize-extra)
        python3 -B "$p/stage35.py" "$w/extra-summary.json" "bf16=$w/extra-bf16.jsonl.gz" \
            "frozen=$w/extra-frozen.jsonl.gz" "candidate=$w/extra-pv.jsonl.gz" --section extended44
        ;;
    *) echo "Pick a step from research/s5000_pv/HANDOFF_R44.md" >&2; exit 2 ;;
esac
