"""Create a replay launcher with the same device and inputs as the serving test."""

from pathlib import Path
import sys


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one launcher match for {old!r}")
    return text.replace(old, new)


source_file, target_file, name = sys.argv[1:]
joint = name.startswith("c8-shared-joint-replay-")
assert joint or name.startswith("c8-shared-main-k-replay-")
if joint:
    entry = "bench_joint_preparation.py" if "-prep-" in name else "bench_shared_joint_kv.py"
else:
    entry = "bench_shared_main_k.py"
source = Path(source_file).read_text()
original = "qk-prefill-score-nd-vreq8-handoff-replay-v4"
changes = (
    (f"name={original}", f"name={name}"),
    ('input="$root/$name-input"', 'input="$root/$name/input"\nshared="$root/c8-shared-main-k-build-v1"\n'
     'test "$(cat "$shared/driver.status")" = 0\n'
     '(cd "$shared" && sha256sum --quiet --strict -c result-sha256.txt)'),
    ('mkdir "$output"\ncleanup()', 'test -d "$output"\ncleanup()'),
    ("ascend-qk-bench-device4.lock", "ascend-baselines.lock"),
    ("for device in 0; do", "for device in 0 1; do"),
    ("proc-mem -i 2", "proc-mem -i 1"),
    ("ASCEND_VISIBLE_DEVICES=4", "ASCEND_VISIBLE_DEVICES=2"),
    ('-v "$events:/events:ro"', '-v "$events:/events:ro" -v "$shared:/shared-main:ro"'),
    ("bench_qk_int8_handoff_replay.py /result/report.json",
     entry + " /result/report.json"),
)
for old, new in changes:
    source = edit(source, old, new)
if "-core-profile-" in name:
    source = edit(source, entry + " /result/report.json", entry + " /result/report.json --profile-core")
if joint or name.endswith(("-v2", "-v3")):
    source = edit(source, 'shared="$root/c8-shared-main-k-build-v1"',
                  'shared="$root/c8-shared-main-k-build-v1"\nscalar="$root/c8-shared-main-k-build-v2"\n'
                  'test "$(cat "$scalar/driver.status")" = 0\n'
                  '(cd "$scalar" && sha256sum --quiet --strict -c result-sha256.txt)')
    source = edit(source, '-v "$shared:/shared-main:ro"',
                  '-v "$shared:/shared-main:ro" -v "$scalar:/shared-scalar:ro"')
if "-native-" in name:
    source = edit(source, 'scalar="$root/c8-shared-main-k-build-v2"',
                  'scalar="$root/c8-shared-main-k-build-v2"\n'
                  'native="$root/c8-native-q-fold-build-v1"\n'
                  'test "$(cat "$native/driver.status")" = 0\n'
                  '(cd "$native" && sha256sum --quiet --strict -c result-sha256.txt)')
    source = edit(source, '-v "$scalar:/shared-scalar:ro"',
                  '-v "$scalar:/shared-scalar:ro" -v "$native:/native-q-fold:ro"')
Path(target_file).write_text(source)
