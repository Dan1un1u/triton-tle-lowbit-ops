#!/usr/bin/env bash
# Use one private evidence directory and a single physical card per A/B.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
: "${D:?Create and export a private evidence directory}"
: "${A:?Set the immutable A assets root}"
: "${BOARD:?Choose one free physical board}"
[[ $D != *$'\n'* && $A != *$'\n'* ]]

F=$(dirname "$(realpath "$0")")
B=$(realpath -e "$F/../protected910c")
D=$(realpath -e "$D")
A=$(realpath -e "$A")
[[ $BOARD =~ ^[0-7]$ && -d "$D" && -d "$A" && "$D" != "$A" && "$D" != / ]]
cd "$D"
# Never switch boards or source trees inside a run directory.
if [[ -s board ]]; then
    [[ $(cat board) == "$BOARD:$F:$A" ]]
else
    (set -o noclobber; echo "$BOARD:$F:$A" > board)
fi
base=(--board "$BOARD" --output "$D" --assets "$A" --anchors b)
die=(--board "$BOARD" --ready --export --edge-pack "$D/edge")
r7=r7+den+center+native+prefix
mixed=qfour+$r7
score=wide+$r7
active_orbit=(15 32 34 36)

# No tailing of unfinished output. Use paths only after exit and file validation.
evidence() {
    local tag=$1 marker=$2 suffix=$3
    shift 3
    [[ $tag =~ ^[A-Za-z0-9_-]+$ ]]
    [[ ! -e $tag.log && ! -e $tag.path ]]
    "$@" | tee "$tag.log"
    local pointer
    pointer=$(awk -v key="$marker" '$1==key{print $2}' "$tag.log")
    [[ -n "$pointer" && -s "$pointer$suffix" ]]
    if [[ $marker == STAGED ]]; then
        echo "$pointer" > "$tag.path"
    else
        echo "$pointer$suffix" > "$tag.path"
    fi
}
# The replay supplies actual binaries and device results, not just source flags.
replay() {
    local tag=$1 shape=$2
    shift 2
    evidence "$tag" STAGED /c8-paged-int8-pv-replay-v11/report.json \
        python3 "$F/screen.py" "$(cat "b$shape.path")" "$@" "${die[@]}"
}
study() {
    local tag=$1
    shift
    evidence "$tag" PAIRED /c8-result.json python3 "$F/study.py" \
        --board "$BOARD" --assets "$A" --tail "$(cat b32768.path)" --mid "$(cat b16384.path)" "$@"
}
# Match the two verified pilots to a live, fully compared graph on this board.
require_writers() {
    test -s verify.path
    python3 -B - "$F" "$BOARD" <<'PY'
import sys
from pathlib import Path
if not __debug__:
    sys.exit("Assertions required")
sys.path.insert(0,sys.argv[1])
from numeric_audit import writers, digest
from score import pointer
root=Path.cwd()
report=writers(root,"verify",pointer(root,"value"),pointer(root,"token"))
assert report["board"] == int(sys.argv[2])
assert report["token"]["independent_reference"] == digest(Path(sys.argv[1])/"token_verify.py")
assert report["token"]["digest"] == digest(Path(sys.argv[1])/"token_runtime.py")
assert report["value"]["variant"] == "128_0"
PY
}

# Alternate score layouts and incremental exact writers.
variant() {
    case "$1" in
        base) args=() ;;
        plain4|tail9)
            local active_orbit=(15 32 34 36)
            if [[ $1 == tail9 ]]; then active_orbit=(15 22 24 25 26 27 28 30 32 34 36 37 39); fi
            variant precise ;;
        bound9)
            variant range_ordered9
            args+=(--fia "$D/fia" --verified-host "$(cat bindLong9F.path)" "$(cat bindLong9R.path)") ;;
        range_ordered9)
            local active_orbit=(15 22 24 25 26 27 28 30 32 34 36 37 39)
            variant range_ordered ;;
        bound)
            variant range_ordered
            args+=(--fia "$D/fia" --verified-host "$(cat bindWideF.path)" "$(cat bindWideR.path)") ;;
        range|range_ordered)
            if [[ $1 == range ]]; then variant precise; else variant ordered; fi
            args+=(--mass-panels "$(cat mass16384.path)" "$(cat mass24576.path)" "$(cat mass32768.path)") ;;
        precise|ordered)
            local select="$1"
            require_writers
            if [[ $select == ordered ]]; then variant reduce_fast; else variant both; fi
            args+=(--gate-math div "$D/build_gate" "${GATE_PROOF:-$F/evidence/gate7.json}") ;;
        reduce_fast)
            require_writers
            variant both
            args+=(--reduction scaled "$D/build_route/obj" "$(cat route_fast_probe.path)"
                   --route-pinned --route-fast "$D/build_restore" "$(cat route_parts.path)") ;;
        reduce_scaled|reduce_tree|reduce_pair)
            require_writers
            variant both
            args+=(--reduction "${1#reduce_}" "$D/build_route/obj" "$(cat route_probe.path)") ;;
        projected)
            variant both
            args+=(--projected "$D/scales/projected.json") ;;
        narrow_io)
            variant narrow
            args+=(--value-writer "$(cat value.path)" 128_0 --token-writer "$(cat token.path)") ;;
        narrow) args=(--variant "$(cat mix32.path)" "$mixed" --mid-variant "$(cat mix16.path)" "$r7"
            --keep-orbit 15 32 34 36 --slots) ;;
        wide|values|both)
            args=(--mid-variant "$(cat mix16.path)" "$r7"
                --fp16-scores "$(cat wide24.path)" "$(cat wide32.path)"
                --keep-orbit "${active_orbit[@]}" --slots)
            if [[ $1 == values || $1 == both ]]; then
                args+=(--value-writer "$(cat value.path)" 128_0)
            fi
            if [[ $1 == both ]]; then
                args+=(--token-writer "$(cat token.path)")
            fi ;;
        *) echo "Unknown variant $1" >&2; exit 2 ;;
    esac
}

case "$1" in
    anchors)
        python3 "$F/campaign.py" anchors "${base[@]}" --profile --prefix b
        mkdir edge
        bash "$F/build_edges.sh" "$D/edge"
        ;;
    replay)
        replay mix16 16384 "$r7" --rounds 60 --profile
        replay mix32 32768 qfour "$mixed" --rounds 72 --profile --vendor
        replay wide24 24576 "$mixed" "$score" --rounds 56 --wide-source "$(cat b16384.path)"
        replay wide32 32768 "$mixed" "$score" --rounds 56 --profile --vendor --wide-source "$(cat b16384.path)"
        python3 "$F/panel.py" --dir "$D" --save panel.json mix16 mix32 wide24 wide32
        ;;
    bf)
        evidence "$2" RESULT "" python3 "$B/bf16_recall.py" --board "$BOARD" --private --timing
        ;;
    skew)
        replay skew 32768 "$score" "$score+pad0" "$score+pad32" "$score+pad64" "$score+pad96" "$score+pad128" "$score+pad192" \
            --rounds 64 --profile --wide-source "$(cat b16384.path)"
        python3 "$F/stripe_gap.py" --dir "$D" --tag skew --save skew.json
        ;;
    range_panels)
        replay mass16384 16384 "$r7" "$r7+limit68" --rounds 40
        for size in 24576 32768; do
            replay "mass$size" "$size" "$score" "$score+limit68" --rounds 40 --wide-source "$(cat b16384.path)"
        done
        python3 "$F/upper_mass.py" "$(cat mass16384.path)" "$(cat mass24576.path)" "$(cat mass32768.path)" --save mass.json
        ;;
    range_capture)
        [[ $2 == precise || $2 == range ]]
        variant "$2"
        study "$3" "${args[@]}" --part long:2:12:1 --parts-shadow --witness
        ;;
    range_cpu)
        proof=$(dirname "$(cat "$2.path")")
        python3 "$F/peak_range.py" "$proof" --full --save "$2-range.json"
        ;;
    long_shadow)
        [[ $2 == plain4 || $2 == tail9 ]]
        variant "$2"
        opts=$(python3 -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' "${args[@]}")
        python3 "$F/campaign.py" paired "${base[@]}" --prefix "$2" --sets long --flags="$opts"
        python3 "$F/score.py" --board "$BOARD" --output "$D" --prefix "$2" --sets long --save "$2-summary.json"
        python3 "$F/shadow_stats.py" --output "$D" --prefix "$2" --sets long --save "$2-stats.json"
        python3 "$F/risk_map.py" --dir "$D" --prefix "$2" --shadow "$2-stats.json" --save "$2-risk.json" --long-only
        ;;
    pilot)
        study qaPilot --part lookup:2:0:16 --part long:0:0:16 --part fresh:0:0:16 --part fresh:8:0:16
        ;;
    capture_served)
        [[ ${3:-bound} == bound || ${3:-bound} == bound9 ]]
        variant "${3:-bound}"
        study "$2" "${args[@]}" --part long:2:12:1 --arms guard --trajectory
        ;;
    verify_served)
        [[ ${3:-bound} == bound || ${3:-bound} == bound9 ]]
        proof=$(dirname "$(cat "$2.path")")
        python3 "$F/trajectory_cpu.py" "$proof" --matched "$(cat "${3:-bound}-long0.path")" --save "$2-check.json"
        ;;
    followup_bound|followup_bound9)
        [[ $3 == forward || $3 == reverse ]]
        variant "${1#followup_}"
        study "$2" "${args[@]}" --free --workload "$3" --large
        ;;
    followup_bf)
        [[ $3 == forward || $3 == reverse ]]
        evidence "$2" RESULT "" python3 "$F/workload.py" --board "$BOARD" --assets "$A" --direction "$3" --large
        ;;
    followup_pair|range_pair)
        [[ $2 == range || $2 == range_ordered ]]
        [[ $4 == forward || $4 == reverse ]]
        variant "$2"
        if [[ $1 == followup_pair ]]; then args+=(--large); fi
        study "$3" "${args[@]}" --free --workload "$4" --mass-pair
        ;;
    shared_fix)
        names=()
        for kind in limit68 scale512 shared512 early64 earlyset early512; do
            names+=("$score+$kind")
        done
        replay shared_fix 32768 "${names[@]}" --rounds 80 --profile --wide-source "$(cat b16384.path)"
        python3 "$F/fix_ir.py" "$(cat shared_fix.path)" --save "$D/fix-ir.json"
        python3 "$F/shared_fix.py" --dir "$D" --tag shared_fix --save "$D/shared_fix.json"
        ;;
    notify_p)
        replay notify_p 32768 "$score" "$score+postmerge" "$score+premerge" "$score+postsum" "$score+presum" \
            --rounds 64 --profile --wide-source "$(cat b16384.path)"
        python3 "$F/release_p.py" --dir "$D" --tag notify_p --save "$D/notify_p.json"
        ;;
    cut_vector|cut_joint)
        if [[ $1 == cut_vector ]]; then
            cuts=(no-mass no-mass+no-exp no-mass+no-exp+no-max no-merge no-restore
                  no-read no-qkw no-pvw no-qkw+no-pvw no-qkm+no-pvm
                  no-p+no-k+no-v no-read+no-mass+no-exp+no-max)
        else
            cuts=(no-mass no-qkw+no-pvw no-mass+no-qkw+no-pvw no-mass+no-merge
                  no-mass+no-merge+no-qkw+no-pvw no-mass+no-exp+no-max+no-read
                  no-mass+no-exp+no-max+no-read+no-qkw+no-pvw
                  no-mass+no-exp+no-max+no-read+no-qkm+no-pvm
                  no-mass+no-exp+no-max+no-read+no-p+no-k+no-v)
        fi
        variants=("$score")
        for item in "${cuts[@]}"; do variants+=("$score+$item"); done
        evidence "$1" STAGED /c8-paged-int8-pv-replay-v11/report.json \
            python3 "$F/screen.py" "$(cat b32768.path)" "${variants[@]}" --board "$BOARD" \
            --ready --cost-probes --profile --rounds 40 --wide-source "$(cat b16384.path)" --edge-pack "$D/edge"
        python3 "$F/panel.py" --dir "$D" --diagnostics --save "$D/$1.json" "$1"
        ;;
    vector_clocks)
        python3 "$F/measure_vector.py" "$(cat b32768.path)" --board "$BOARD" \
            --wide-source "$(cat b16384.path)" --edge-pack "$D/edge" --save "$D/vector_clocks.json"
        ;;
    gate_build)
        gate=${GATE_SOURCE:-"$F/../../../backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/kernels/swiglu_band.cce"}
        test -s "$gate"
        mkdir "$D/build_gate"
        bash "$F/build_gate.sh" "$D/build_gate" "$gate"
        ;;
    gate_probe)
        require_writers
        variant both
        study gate_test "${args[@]}" --free --gate-probe "$D/build_gate"
        python3 "$F/gate_evidence.py" --input "$(cat gate_test.path)" --save gate_test.json
        ;;
    route_localize)
        require_writers
        variant both
        study layers "${args[@]}" --free --localize
        python3 "$F/down_evidence.py" layers --input "$(cat layers.path)" --board "$BOARD" --save layers.json
        ;;
    route_build)
        image=local/flagos-qwen3-int8:ascend-flagtree-2507
        [[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
        frozen=$(cd "$B"; python3 -c 'import run; print(run.FROZEN)')
        hf=$frozen/profile-32k-prefill-down-fp16-handoff-build-v1
        test -s "$hf/half.mlir"
        mkdir "$D/build_route"
        docker run --rm --runtime=runc --network none --pull=never --ipc private --cpus 4 \
            -v "$F:/src:ro" -v "$hf:/base:ro" -v "$D/build_route:/tmp/build" --entrypoint /bin/bash "$image" -c '
                set -eo pipefail
                source /usr/local/Ascend/cann-9.0.0/set_env.sh
                bash /src/build_route.sh /tmp/build/obj'
        ;;
    route_parts)
        mkdir "$D/build_restore"
        bash "$F/build_restore.sh" "$D/build_restore"
        evidence route_parts RESULT "" python3 "$F/probe_route_parts.py" \
            "$(cat b32768.path)" "$D/build_restore" --board "$BOARD"
        ;;
    stream_probe)
        mkdir "$D/build_stream"
        bash "$F/build_stream.sh" "$D/build_stream"
        evidence stream_probe RESULT "" python3 "$F/stream_probe.py" \
            --anchor "$(cat b32768.path)" --control "$D/build_restore" \
            --trial "$D/build_stream" --board "$BOARD" --save "$D/stream.json"
        ;;
    route_fast_probe|route_fast_checked)
        require_writers
        if [[ $1 == route_fast_checked ]]; then variant precise; else variant both; fi
        study route_fast_probe "${args[@]}" --free --route-test "$D/build_route/obj" \
            --route-pinned --route-fast "$D/build_restore" "$(cat route_parts.path)"
        python3 "$F/down_evidence.py" probe --input "$(cat route_fast_probe.path)" --board "$BOARD" --save route_fast_probe.json
        ;;
    route_range)
        require_writers
        variant both
        study route_range "${args[@]}" --free --route-test "$D/build_route/obj" --route-range
        python3 "$F/down_evidence.py" range --input "$(cat route_range.path)" --board "$BOARD" --save route_range.json
        ;;
    route_probe)
        require_writers
        variant both
        study route_probe "${args[@]}" --free --route-test "$D/build_route/obj"
        python3 "$F/down_evidence.py" probe --input "$(cat route_probe.path)" --board "$BOARD" --save route_probe.json
        ;;
    route_check)
        [[ $2 == ordered || $2 == reduce_fast || $2 == reduce_scaled || $2 == reduce_tree || $2 == reduce_pair ]]
        variant "$2"
        study "$2-check" "${args[@]}" --arms guard --reduction-check \
            --part lookup:2:0:1 --part long:0:0:1 --part fresh:0:0:1 --part fresh:8:0:1
        python3 "$F/down_evidence.py" audit --input "$(cat "$2-check.path")" --board "$BOARD" --save "$2-check.json"
        ;;
    build_host)
        image=local/flagos-qwen3-int8:ascend-flagtree-2507
        [[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
        mkdir "$D/fia"
        docker run --rm --runtime=runc --network none --pull=never --ipc private --cpus 6 \
            -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
            -v "$F:/src:ro" -v "$D/fia:/build:rw" --entrypoint /bin/bash "$image" -c '
                set -eo pipefail
                source /usr/local/Ascend/cann-9.0.0/set_env.sh
                export PYTHONPATH=/opt/flagos-flagtree:/src:$PYTHONPATH
                bash /src/build_fia.sh /build'
        ;;
    host_grid)
        variant precise
        if [[ $2 == typed ]]; then
            args+=(--fia "$D/fia")
        else
            [[ $2 == python ]]
        fi
        study "$3" "${args[@]}" --free --host-grid
        python3 "$F/placement.py" "$(cat "$3.path")" --board "$BOARD" --save "$3.json"
        ;;
    host_stability)
        require_writers
        variant both
        study "$2" "${args[@]}" --fia "$D/fia" --fia-trial --fia-documents "$3" --fia-stability
        python3 "$F/host_stability.py" --input "$(cat "$2.path")" --board "$BOARD" --save "$D/$2.json"
        ;;
    host_pair|host_ordered|host_range|host_range9)
        require_writers
        case $1 in
            host_pair) variant both ;;
            host_ordered) variant ordered ;;
            host_range) variant range_ordered ;;
            host_range9) variant range_ordered9 ;;
        esac
        study "$2" "${args[@]}" --fia "$D/fia" --fia-trial --fia-documents "$3"
        python3 "$F/host_pair.py" --input "$(cat "$2.path")" --board "$BOARD" --save "$D/$2.json"
        ;;
    documents)
        [[ $4 == forward || $4 == reverse ]]
        if [[ $2 == bf ]]; then
            evidence "$3" RESULT "" python3 "$F/workload.py" --board "$BOARD" --assets "$A" --direction "$4"
        else
            variant "$2"
            if [[ $2 == both || $2 == projected ]]; then require_writers; fi
            study "$3" "${args[@]}" --free --workload "$4"
        fi
        ;;
    prepare_bound|prepare_bound9)
        name=${1#prepare_}
        variant "$name"
        phases=(quality timing profile large capture)
        for phase in "${phases[@]}"; do
            case "$phase" in
                quality) options=(--arms guard --part long:2:12:1) ;;
                timing) options=(--free) ;;
                profile) options=(--trace-only) ;;
                large) options=(--free --workload forward --large) ;;
                capture) options=(--arms guard --part long:2:12:1 --trajectory) ;;
            esac
            evidence "prepare_${name}_$phase" CHECKED /pv_config.json python3 "$F/study.py" \
                --board "$BOARD" --assets "$A" --tail "$(cat b32768.path)" --mid "$(cat b16384.path)" \
                "${args[@]}" --prepare-only "${options[@]}"
        done
        ;;
    timing|profile|witness)
        variant "$2"
        if [[ $2 == both || $2 == narrow_io || $2 == projected ]]; then require_writers; fi
        case "$1" in
            timing) study "$3" "${args[@]}" --free ;;
            profile)
                if [[ $2 == reduce_* || $2 == ordered || $2 == range_ordered ]]; then
                    echo "Profile the checked bound policy or the ordinary Down path" >&2; exit 2
                fi
                study "$3" "${args[@]}" --trace-only
                python3 "$F/device_report.py" "$(dirname "$(cat "$3.path")")" --save "$3.json"
                ;;
            witness)
                if [[ $2 == reduce_* || $2 == ordered || $2 == range_ordered || $2 == bound || $2 == bound9 ]]; then
                    echo "Use the same attention in precise, and run route_check separately" >&2; exit 2
                fi
                study "$3" "${args[@]}" --part old:0:0:1 --parts-shadow --witness
                python3 "$F/reference.py" "$(dirname "$(cat "$3.path")")" --workers 8 --threads 2
                ;;
        esac
        ;;
    writer_ab)
        require_writers
        variant both
        study oldFirst "${args[@]}" --free --io-pair triton
        study newFirst "${args[@]}" --free --io-pair vector
        python3 "$F/writer_trial.py" --output "$D" --board "$BOARD" \
            --labels oldFirst newFirst --save writer-graphs.json
        ;;
    prepare_sources)
        variant wide
        evidence prepared CHECKED /pv_config.json python3 "$F/study.py" \
            --board "$BOARD" --assets "$A" --tail "$(cat b32768.path)" --mid "$(cat b16384.path)" \
            "${args[@]}" --prepare-only --free
        ;;
    writers|writers_checked)
        if [[ $1 == writers_checked ]]; then
            source_files=$(dirname "$(cat prepared.path)")
            test -s "$D/build_gate/div.o"
        else
            source_files=$(dirname "$(dirname "$(dirname "$(cat "$2.path")")")")/w8a8-input
        fi
        test -s "$source_files/c8_prefill_source.py"
        mkdir writers
        bash "$F/build_values.sh" "$D/writers"
        bash "$F/build_token.sh" "$D/writers"
        for tag in value token; do
            evidence "$tag" RESULT "" python3 "$F/probe_$tag.py" --board "$BOARD" \
                "$(cat b32768.path)" "$source_files" "$D/writers"
        done
        variant both
        if [[ $1 == writers_checked ]]; then
            args+=(--gate-math div "$D/build_gate" "${GATE_PROOF:-$F/evidence/gate7.json}")
        fi
        study verify "${args[@]}" --part old:0:0:1 --arms guard --check-tokens
        ;;
    fit|score_precision)
        : "${DEV_CAPTURE:?Set route A calibration capture root}"
        : "${SECOND_CAPTURE:?Set disjoint diagnostic capture root}"
        test -s "$DEV_CAPTURE/c8-result.json"
        test -s "$SECOND_CAPTURE/c8-result.json"
        image=local/flagos-qwen3-int8:ascend-flagtree-2507
        [[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
        if [[ $1 == score_precision ]]; then
            mkdir "$D/score_precision"
            docker run --rm --runtime=runc --network none --pull=never --ipc private --cpus 6 \
                -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
                -v "$F:/src:ro" -v "$DEV_CAPTURE:/dev-activation:ro" -v "$SECOND_CAPTURE:/second:ro" \
                -v "$A/keyScale1:/asset/keyScale1:ro" -v "$A/vcal1:/asset/vcal1:ro" \
                -v "$D/score_precision:/output" --entrypoint /bin/bash "$image" -c '
                    set -eo pipefail
                    source /usr/local/Ascend/cann-9.0.0/set_env.sh
                    export PYTHONPATH=/opt/flagos-flagtree:/src:$PYTHONPATH
                    python3 -B /src/score_handoff.py /dev-activation /asset /output/dev.json --queries 48
                    python3 -B /src/score_handoff.py /second /asset /output/test.json --independent --queries 48'
            python3 -B "$F/score_summary.py" score_precision/dev.json score_precision/test.json score_precision/summary.json
            exit 0
        fi
        mkdir "$D/scales"
        docker run --rm --runtime=runc --network none --pull=never --ipc private --cpus 6 \
            -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
            -v "$F:/src:ro" -v "$DEV_CAPTURE:/dev-activation:ro" -v "$SECOND_CAPTURE:/second:ro" \
            -v "$A/keyScale1:/asset/keyScale1:ro" -v "$A/vcal1:/asset/vcal1:ro" \
            -v "$D/scales:/output" --entrypoint /bin/bash "$image" -c '
                set -eo pipefail
                source /usr/local/Ascend/cann-9.0.0/set_env.sh
                export PYTHONPATH=/opt/flagos-flagtree:/src:$PYTHONPATH
                python3 -B -u /src/value_sensitivity.py /dev-activation /second /asset /output --threads 6'
        python3 -B - "$F" "$D/scales/projected.json" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import scale_pair
scale_pair.validate(Path(sys.argv[2]))
PY
        ;;
    reserve)
        : "${FLOAT_MODEL:?Choose the local tokenizer directory from the BF16 checkpoint}"
        bash "$F/make_unseen.sh" "$A" "$FLOAT_MODEL" "$D"
        for ctx in 16384 32768; do ln -s "$D/b$ctx.path" "$D/reserved692/b$ctx.path"; done
        ;;
    reserve_followup)
        : "${FLOAT_MODEL:?Choose the local tokenizer directory from the BF16 checkpoint}"
        mkdir "$D/confirm"
        bash "$F/make_followup.sh" "$A" "$FLOAT_MODEL" "$D/confirm" "$D/reserved692"
        ;;
    confirm_fresh|confirm_repeat|confirm_fresh9|confirm_repeat9)
        steps=(native candidate report)
        settings=(--directory "$D/confirm")
        if [[ $1 == confirm_repeat* ]]; then settings=(--directory "$D" --repeat); fi
        if [[ $1 == *9 ]]; then
            variant bound9
            steps=(candidate report)
            settings+=(--compare-orbit)
        else
            variant bound
        fi
        opts=$(python3 -c 'import shlex,sys;print(shlex.join(sys.argv[1:]))' "${args[@]}")
        for step in "${steps[@]}"; do
            python3 "$F/confirm_policy.py" "$step" --board "$BOARD" "${settings[@]}" \
                --anchors "$D" --flags="$opts"
        done
        ;;
    reserved|reserved_precise)
        require_writers
        stages=(native candidate report)
        configure=()
        if [[ $1 == reserved_precise ]]; then
            test -s "$D/reserved692/heldout.json"
            configure=(--secondary)
            stages=(candidate report)
            variant precise
        else
            variant both
        fi
        opts=$(python3 -c 'import shlex,sys;print(shlex.join(sys.argv[1:]))' "${args[@]}")
        for step in "${stages[@]}"; do
            python3 "$F/reserved.py" "$step" --board "$BOARD" --dir "$D/reserved692" "${configure[@]}" --flags="$opts"
        done
        ;;
    make_extra)
        : "${FLOAT_MODEL:?Choose the local tokenizer directory from the BF16 checkpoint}"
        image=local/flagos-qwen3-int8:ascend-flagtree-2507
        [[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
        test -s "$FLOAT_MODEL/tokenizer.json"
        mkdir "$D/extra"
        docker run --rm --runtime=runc --network none --pull=never --ipc private --cpus 4 \
            -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
            -e TOKENIZERS_PARALLELISM=false -v "$F:/src:ro" -v "$A/records1:/assets:ro" \
            -v "$B:/generator:ro" -v "$D/extra:/out:rw" -v "$FLOAT_MODEL:/models/float:ro" \
            --entrypoint /bin/bash "$image" -c '
                set -eo pipefail
                source /usr/local/Ascend/cann-9.0.0/set_env.sh
                export PYTHONPATH=/opt/flagos-flagtree:/src:$PYTHONPATH
                python3 -B /src/seeded.py /assets /generator /out'
        for seed in 2026122500 2026123000; do
            for key in native1 keyScale1 vcal1; do ln -s "$A/$key" "$D/extra/$seed/$key"; done
            for ctx in 16384 24576 32768; do ln -s "$D/b$ctx.path" "$D/extra/$seed/b$ctx.path"; done
        done
        ;;
    extra)
        require_writers
        for seed in 2026122500 2026123000; do
            dest="$D/extra/$seed"
            params=(--board "$BOARD" --output "$dest" --assets "$dest" --anchors b --sets records)
            python3 "$F/campaign.py" native "${params[@]}" --prefix n
            arms=(fused retained)
            case "${2:-}" in
                projected|precise|ordered|range|range_ordered|bound|bound9) arms=("$2") ;;
                "") ;;
                *) echo "Unknown extra arm $2" >&2; exit 2 ;;
            esac
            for arm in "${arms[@]}"; do
                case "$arm" in
                    fused) variant both; mode=paired ;;
                    retained) variant narrow_io; mode=guard ;;
                    precise|ordered|range|range_ordered|bound|bound9) variant "$arm"; mode=guard ;;
                    projected) variant projected; args+=(--table-pair); mode=guard ;;
                esac
                opts=$(python3 -c 'import sys,shlex; print(shlex.join(sys.argv[1:]))' "${args[@]}")
                python3 "$F/campaign.py" "$mode" "${params[@]}" --prefix "$arm" --flags="$opts"
                python3 "$F/score.py" --board "$BOARD" --output "$dest" --prefix "$arm" \
                    --sets records --save "$dest/$arm-summary.json"
            done
        done
        ;;
    native)
        python3 "$F/campaign.py" native "${base[@]}" --prefix n
        ;;
    score)
        controls=()
        case "$2" in
            sync) mode=paired; args=() ;;
            orig) mode=original; args=(); controls=(--original) ;;
            final) mode=guard; variant narrow ;;
            wide) mode=guard; variant wide ;;
            fused) require_writers; mode=paired; variant both ;;
            retained) require_writers; mode=guard; variant narrow_io ;;
            precise|ordered|range|range_ordered|bound|bound9|reduce_*) mode=guard; variant "$2" ;;
            projected) require_writers; mode=guard; variant projected; args+=(--table-pair) ;;
            *) echo "Unknown arm $2" >&2; exit 2 ;;
        esac
        opts=$(python3 -c 'import sys,shlex; print(shlex.join(sys.argv[1:]))' "${args[@]}")
        python3 "$F/campaign.py" "$mode" "${base[@]}" --prefix "$2" --flags="$opts"
        python3 "$F/score.py" --board "$BOARD" --output "$D" --prefix "$2" \
            --save "$2-summary.json" "${controls[@]}"
        ;;
    *) echo 'See README.md for stages' >&2; exit 2 ;;
esac
