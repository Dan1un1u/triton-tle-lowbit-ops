"""Adapt the validated real-fixture runner to the probability workspace A/B."""

from pathlib import Path
import sys


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def prepare(base, name):
    text = replace(base, "name=c8-shared-joint-replay-native-core-profile-v2\n", f"name={name}\n")
    text = replace(text, "flock -w 1000 9\n",
                   "flock -w 1000 9\n"
                   """npu-smi info -m | awk '$1==1 && $2==0 && $3==2 {print $1,$2,$3; good=1} END {exit !good}' > "$output/board-die.txt"
""")
    mount = '    -v "$prior-input:/prior:ro"'
    library = 'native="$root/c8-native-q-fold-build-v1"\n'
    if name.startswith(("c8-score16-replay-", "c8-fused-value-prep-replay-")):
        text = replace(text, mount, '    -v "$mid/optimized/fixtures:/mid-fixtures:ro" \\\n' + mount)
        text = replace(text, library, library + 'mid="$root/qk-prefill-mid-real-capture"\n'
                                               'test "$(cat "$mid/exit-status")" = 0\n')
        entry = "bench_c8_score16.py" if name.startswith("c8-score16-replay-") else "bench_c8_fused_value_prepare.py"
        entry += " /result/report.json"
        if name.startswith("c8-fused-value-prep-replay-native-"):
            text = replace(text, library, library + '''
native_value="$root/c8-fused-value-native-build-v1"
test "$(cat "$native_value/driver.status")" = 0
(cd "$native_value" && sha256sum --strict --quiet -c result-sha256.txt)
''')
            text = replace(text, mount, '    -v "$native_value:/native-value:ro" \\\n' + mount)
            entry += " /native-value/native-c8-value.o"
        return replace(text, "bench_shared_joint_kv.py /result/report.json --profile-core", entry)
    text = replace(text, mount, '    -v "$schedule:/schedule:ro" -v "$mid/optimized/fixtures:/mid-fixtures:ro" \\\n' + mount)
    text = replace(text, library, library + '''
schedule="$root/c8-probability-order-build-v1"
mid="$root/qk-prefill-mid-real-capture"
test "$(cat "$schedule/driver.status")" = 0
(cd "$schedule" && sha256sum --strict --quiet -c result-sha256.txt)
test "$(cat "$mid/exit-status")" = 0
''')
    entry = "bench_c8_probability_order.py /result/report.json"
    if name.startswith("c8-value-pair-stream-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-value-pair-stream-build-v2"')
        text = replace(text, library, library + '''
native_value="$root/c8-fused-value-native-build-v1"
test "$(cat "$native_value/driver.status")" = 0
(cd "$native_value" && sha256sum --strict --quiet -c result-sha256.txt)
''')
        text = replace(text, mount, '    -v "$native_value:/native-value:ro" \\\n' + mount)
        entry = "bench_c8_value_pair_stream.py /result/report.json"
    if name.startswith("c8-probability-ready-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-probability-ready-build-v1"')
        entry += " ready_before_mass"
    if name.startswith("c8-pair-key-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-pair-key-build-v1"')
        entry += " key_bulk key_two"
    if name.startswith("c8-q-load3d-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-q-load3d-build-v2"')
        entry += " q_load3d_hoisted key_two q_load3d"
    if name.startswith("c8-q-packed-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-q-packed-build-v1"')
        entry += " q_packed key_two"
    if name.startswith("c8-score-exp-lut-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-score-exp-lut-build-v2"')
        text = replace(text, "timeout --kill-after=15s 390s docker run", "timeout --kill-after=15s 210s docker run")
        entry += " exp_lut exp_direct"
    if name.startswith("c8-qk-wide-pair-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-qk-wide-pair-build-v2"')
        text = replace(text, "timeout --kill-after=15s 390s docker run", "timeout --kill-after=15s 240s docker run")
        entry += " wide_pair wide_late"
    if name.startswith("c8-qk-wide-unit-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-qk-wide-unit-build-v1"')
        text = replace(text, "timeout --kill-after=15s 390s docker run", "timeout --kill-after=15s 240s docker run")
        entry += " wide_flag wide_late wide_pair"
    if name.startswith("c8-core-scratch-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-core-scratch-build-v1"')
        entry += " core_slots logical_signal"
    if name.startswith("c8-persistent-scratch-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-persistent-scratch-build-v4"')
        if "-diagnose-" in name:
            entry = "diagnose_c8_persistent.py /result/report.json"
        else:
            entry += " persistent_slots persistent_logical"
    if name.startswith("c8-p-dma-bound-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-p-dma-bound-build-v2"')
        entry += " p_roundtrip p_read"
    if name.startswith("c8-value-attention-replay-"):
        text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-value-attention-build-v1"')
        entry = "bench_c8_attention_value_band.py /result/report.json"
    if name.startswith("c8-probability-half-replay-"):
        if name.endswith("-v1"):
            text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-probability-half-build-v1"')
            entry += " p_split_early p_split_late"
        else:
            text = replace(text, 'schedule="$root/c8-probability-order-build-v1"', 'schedule="$root/c8-probability-half-build-v2"')
            entry += " p_split_extra_wait p_split_late p_split_early"
    return replace(text, "bench_shared_joint_kv.py /result/report.json --profile-core", entry)


if __name__ == "__main__":
    original, output, name = sys.argv[1:]
    Path(output).write_text(prepare(Path(original).read_text(), name))
