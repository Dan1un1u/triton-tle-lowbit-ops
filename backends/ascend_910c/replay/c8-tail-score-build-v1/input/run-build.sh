#!/usr/bin/env bash
set -euo pipefail

root=$(realpath -- "$1")
output=$(realpath -- "$2")
project=/data/flagos-qwen3-int8-2507
test -f "$project/.flagos-qwen3-int8"
[[ "$root" == "$project"/reports/quant-attention-resume-* ]]
case "$output" in
    "$root"/c8-probability-order-build-*) variant=launch_order; binary=probability-launch-order ;;
    "$root"/c8-probability-ready-build-*) variant=ready_before_mass; binary=probability-early-ready ;;
    "$root"/c8-pair-key-build-*) variant=pair_key; binary=key-bulk ;;
    "$root"/c8-q-load3d-build-*) variant=q_load3d; binary=key-3d ;;
    "$root"/c8-q-packed-build-*) variant=q_packed; binary=key-packed ;;
    "$root"/c8-core-scratch-build-*) variant=core_scratch; binary=core-slots ;;
    "$root"/c8-persistent-scratch-build-*) variant=persistent; binary=persistent_slots ;;
    "$root"/c8-p-dma-bound-build-*) variant=p_dma_bound; binary=p_roundtrip ;;
    "$root"/c8-value-attention-build-*) variant=value_band; binary=band_reuse ;;
    "$root"/c8-probability-half-build-*) variant=probability_half; binary=p_split_early ;;
    "$root"/c8-value-pair-stream-build-*) variant=value_pair_stream; binary=pair_one ;;
    "$root"/c8-score-exp-lut-build-*) variant=score_exp; binary=exp-lut ;;
    "$root"/c8-qk-wide-pair-build-*) variant=wide_pair; binary=wide_pair ;;
    "$root"/c8-qk-wide-unit-build-*) variant=wide_pair; binary=wide_flag ;;
    "$root"/c8-tail-score-build-v1) variant=tail_score; binary=tail-score ;;
    *) exit 2 ;;
esac
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
scalar="$root/c8-shared-main-k-build-v2"
s8="$root/qk-prefill-score-nd-vreq8-handoff-build-v1"
test "$(cat "$scalar/driver.status")" = 0
test "$(cat "$s8/exit-status")" = 0
(cd "$scalar" && sha256sum --strict --quiet -c result-sha256.txt)
(cd "$s8" && sha256sum --strict --quiet -c result-sha256.txt)

timeout --kill-after=15s 330s docker run --rm --runtime=runc --cpus 2 --pull=never --network none \
    --label flagos.project=qwen3-int8-2507 --name "flagos-$(basename "$output")" \
    -e FLAGOS_PROBABILITY_VARIANT="$variant" -e FLAGOS_PROBABILITY_BINARY="$binary" \
    -v "$output/input:/variant:ro" -v "$output:/result" -v "$scalar:/scalar:ro" -v "$s8:/s8:ro" \
    -v "$root/qk-prefill-k-scale-staged:/staged:ro" -v "$root/qk-prefill-scale-slot-reuse:/scale-pair:ro" \
    -v "$root/qk-prefill-unitflag-v3:/unitflag:ro" -v "$root/qk-prefill-causal-pair-v2:/causal:ro" \
    -v "$root/qk-prefill-query-direct-tile-v2:/query:ro" -v "$root/qk-prefill-qscale-direct-tile:/scale-direct:ro" \
    -v "$root/qk-prefill-resident-v-bf16-epilogue-build:/active:ro" \
    -v "$root/qk-prefill-physical-v-nz-build-v3:/physical:ro" \
    --entrypoint /bin/bash "$image" -c '
        set -eo pipefail
        source /usr/local/Ascend/cann-9.0.0/set_env.sh
        sdk=/usr/local/Ascend/cann-9.0.0
        lib=/opt/flagos-flagtree/triton/backends/ascend/lib/libdevice.10.bc
        targets=("$FLAGOS_PROBABILITY_BINARY")
        extra=()
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == pair_key ]]; then
            targets=(key-two key-bulk)
            bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
                -emit-llvm -c /variant/c8_pair_key.cce -o /result/c8_pair_key.bc
            extra+=(--link-aicore-bitcode=/result/c8_pair_key.bc)
        fi
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == q_load3d ]]; then
            targets=(key-two key-3d key-3d-hoisted)
        fi
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == q_packed ]]; then
            targets=(key-two key-packed)
        fi
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == score_exp ]]; then
            targets=(exp-direct exp-lut)
        fi
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == wide_pair ]]; then
            targets=(wide_late wide_pair)
            if [[ "$FLAGOS_PROBABILITY_BINARY" == wide_flag ]]; then
                targets+=(wide_flag)
            fi
            bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
                -emit-llvm -c /variant/c8_pair_key.cce -o /result/c8_pair_key.bc
            extra+=(--link-aicore-bitcode=/result/c8_pair_key.bc)
        fi
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == core_scratch ]]; then
            targets=(core_slots logical_signal)
            for core in cube vec; do
                flags=()
                if [[ "$core" == vec ]]; then flags=(-DFLAGOS_VECTOR); fi
                bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-"$core" \
                    -emit-llvm "${flags[@]}" -c /variant/c8_core_slot.cce -o "/result/core-slot-$core.bc"
                extra+=("--link-aicore-bitcode=/result/core-slot-$core.bc")
            done
        fi
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == persistent ]]; then
            targets=(persistent_slots persistent_logical)
        fi
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == p_dma_bound ]]; then
            targets=(p_read p_roundtrip)
        fi
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == value_band ]]; then
            targets=(band_reload band_reuse)
            for core in cube vec; do
                flags=()
                if [[ "$core" == cube ]]; then flags=(-DFLAGOS_VALUE_CUBE); fi
                bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-"$core" \
                    -emit-llvm "${flags[@]}" -c /variant/c8_attention_value_band.cce -o "/result/value-band-$core.bc"
                extra+=("--link-aicore-bitcode=/result/value-band-$core.bc")
            done
        fi
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == probability_half ]]; then
            targets=(p_split_late p_split_early p_split_extra_wait)
            bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
                -emit-llvm -c /variant/c8_probability_half.cce -o /result/probability-half.bc
            extra+=(--link-aicore-bitcode=/result/probability-half.bc)
        fi
        artifacts=()
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == wide_pair ]]; then
            artifacts+=(c8_pair_key.bc)
        fi
        if [[ "$FLAGOS_PROBABILITY_VARIANT" == value_pair_stream ]]; then
            targets=(pair_two pair_one)
            bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
                -c /variant/native_c8_value_prepare.cce -o /result/native-c8-value-pair.o
            artifacts+=(native-c8-value-pair.o)
        fi
        for target in "${targets[@]}"; do
            out="/result/$target"
            value_reader=/physical/load_value.bc
            target_extra=("${extra[@]}")
            if [[ "$FLAGOS_PROBABILITY_VARIANT" == wide_pair ]]; then
                mode=$target
                unit_flag=0
                if [[ "$target" == wide_flag ]]; then
                    mode=wide_pair
                    unit_flag=1
                fi
                if [[ "$mode" == wide_pair ]]; then
                    bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
                        "-DFLAGOS_WIDE_UNIT=$unit_flag" -emit-llvm -c /variant/c8_qk_wide_pair.cce -o "$out-qk.bc"
                    target_extra+=("--link-aicore-bitcode=$out-qk.bc")
                    artifacts+=("$target-qk.bc")
                fi
                python3 /variant/lower_c8_qk_wide_pair.py "$mode" /scalar/shared-s8.mlir "$out.mlir"
            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == tail_score ]]; then
                python3 /variant/c8_tail_score_experiment.py lower /scalar/shared-s8.mlir "$out.mlir"
            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == pair_key ]]; then
                python3 /variant/lower_c8_pair_key.py "${target#key-}" /scalar/shared-s8.mlir "$out.mlir"
            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == q_load3d ]]; then
                load3d=0
                lower=two
                if [[ "$target" == key-3d ]]; then load3d=1; fi
                if [[ "$target" == key-3d-hoisted ]]; then
                    load3d=2
                    lower=hoisted_load3d
                fi
                bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
                    "-DFLAGOS_Q_LOAD3D=$load3d" -emit-llvm -c /variant/c8_pair_key.cce -o "$out-qk.bc"
                python3 /variant/lower_c8_pair_key.py "$lower" /scalar/shared-s8.mlir "$out.mlir"
                target_extra+=("--link-aicore-bitcode=$out-qk.bc")
                artifacts+=("$target-qk.bc")
            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == q_packed ]]; then
                packed=0
                lower=two
                if [[ "$target" == key-packed ]]; then
                    packed=1
                    lower=packed_query
                fi
                bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
                    "-DFLAGOS_Q_PACKED=$packed" -emit-llvm -c /variant/c8_pair_key.cce -o "$out-qk.bc"
                python3 /variant/lower_c8_pair_key.py "$lower" /scalar/shared-s8.mlir "$out.mlir"
                target_extra+=("--link-aicore-bitcode=$out-qk.bc")
                artifacts+=("$target-qk.bc")
            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == core_scratch || "$FLAGOS_PROBABILITY_VARIANT" == persistent ]]; then
                python3 /variant/lower_c8_core_scratch.py /scalar/shared-s8.mlir "$out.mlir" "$target"
            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == p_dma_bound ]]; then
                python3 /variant/lower_c8_probability_order.py "$target" /scalar/shared-s8.mlir "$out.mlir"
            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == value_band ]]; then
                python3 /variant/lower_c8_attention_value_band.py "$target" /scalar/shared-s8.mlir "$out.mlir"
            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == probability_half ]]; then
                python3 /variant/lower_c8_probability_half.py "$target" /scalar/shared-s8.mlir "$out.mlir"
            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == value_pair_stream ]]; then
                split=0
                if [[ "$target" == pair_two ]]; then split=1; fi
                value_reader="$out-value-reader.bc"
                bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-cube \
                    "-DFLAGOS_SPLIT_VALUE_COPY=$split" -emit-llvm -c /variant/c8_value_pair_stream.cce -o "$value_reader"
                cp /scalar/shared-s8.mlir "$out.mlir"
                artifacts+=("$target-value-reader.bc")
            elif [[ "$FLAGOS_PROBABILITY_VARIANT" == score_exp ]]; then
                lookup=0
                lower=layout
                if [[ "$target" == exp-lut ]]; then
                    lookup=1
                    lower=table
                fi
                bisheng -x cce -std=c++17 -O2 --cce-aicore-only --cce-aicore-arch=dav-c220-vec \
                    "-DFLAGOS_SCORE_LUT=$lookup" -emit-llvm -c /variant/c8_score_exp_lut.cce -o "$out-score.bc"
                python3 /variant/lower_c8_score_exp_lut.py /scalar/shared-s8.mlir "$out.mlir" "$lower"
                target_extra+=("--link-aicore-bitcode=$out-score.bc")
                artifacts+=("$target-score.bc")
            else
                python3 /variant/lower_c8_probability_order.py "$FLAGOS_PROBABILITY_VARIANT" /scalar/shared-s8.mlir "$out.mlir"
            fi
            "$sdk/tools/bishengir/bin/bishengir-compile" "$out.mlir" --target=Ascend910_9382 \
            --enable-hfusion-compile=false --enable-hivm-compile=false \
            --enable-triton-kernel-compile=false --enable-auto-bind-sub-block=false \
            "--link-aicore-bitcode=$lib" --link-aicore-bitcode=/staged/deq_k_scale.bc \
            --link-aicore-bitcode=/scale-pair/odd_scale_slot.bc --link-aicore-bitcode=/unitflag/qk_layout.bc \
            --link-aicore-bitcode=/causal/causal_mask.bc --link-aicore-bitcode=/query/load_query.bc \
            --link-aicore-bitcode=/scale-direct/gather_qscale.bc --link-aicore-bitcode=/active/epilogue-bf16.bc \
            --link-aicore-bitcode=/active/write_pv.bc "--link-aicore-bitcode=$value_reader" \
            --link-aicore-bitcode=/s8/load_probability_nz.bc --link-aicore-bitcode=/s8/store_probability_nz.bc \
            --link-aicore-bitcode=/s8/score_cube.bc --link-aicore-bitcode=/s8/score_vector.bc \
            --link-aicore-bitcode=/scalar/load_shared_c8_key.bc --link-aicore-bitcode=/scalar/shared_fixpipe_scalar.bc \
                "${target_extra[@]}" -o "$out" >"$out.log" 2>&1
            test -s "$out.o"
            ! grep -qi "error:" "$out.log"
            artifacts+=("$target.mlir" "$target.o")
        done
        cd /result
        sha256sum "${artifacts[@]}" > result-sha256.txt
    '
