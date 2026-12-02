"""Build and replay the interior-event diagnostic with the verified 32K fixtures."""
import argparse
import tarfile

from prepare_e2e_hccl_mode import prepare
from prepare_probes import inputs
from prepare_run import HERE, replace_line


BUILD_TEMPLATE = "qk-prefill-pipeline-bound-build-v2"
REPLAY_TEMPLATE = "qk-prefill-pipeline-bound-replay-v3"
BUILD = "qk-prefill-wait-bound-build-v1"
REPLAY = "qk-prefill-wait-bound-replay-v1"


def template(name):
    with tarfile.open(HERE / "prepared" / name / "input.tgz") as archive:
        return {entry: archive.extractfile(entry).read().decode() for entry in archive.getnames()}


def build():
    files = template(BUILD_TEMPLATE)
    script = replace_line(files["run.sh"], f"name={BUILD_TEMPLATE}", f"name={BUILD}")
    start = script.index("    for variant in no_arithmetic")
    end = script.index('    "$sdk/tools/bishengir/bin/bishengir-compile"', start)
    script = script[:start] + """    variant=skip_interior_events
    python3 /variant/lower_prefill_wait_bound.py /active/wide-bf16.mlir "/result/$variant.mlir"
""" + script[end:]
    script = replace_line(
        script,
        "    done\n    cd /result\n    sha256sum no_arithmetic.mlir no_arithmetic.o no_score_read.mlir "
        "no_score_read.o reuse_probability.mlir reuse_probability.o > result-sha256.txt",
        '    cd /result\n    sha256sum "$variant.mlir" "$variant.o" > result-sha256.txt',
    )
    files.update(inputs("lower_prefill_wait_bound.py", "prepare_run.py"), **{"run.sh": script})
    prepare(BUILD, 277, files)


def replay():
    files = template(REPLAY_TEMPLATE)
    script = replace_line(files["run.sh"], f"name={REPLAY_TEMPLATE}", f"name={REPLAY}")
    script = replace_line(
        script,
        f'paired="$root/{BUILD_TEMPLATE}"',
        f'''events="$root/{BUILD}"
test "$(cat "$events/exit-status")" = 0
(cd "$events" && sha256sum --strict --quiet -c result-sha256.txt)
paired="$root/{BUILD_TEMPLATE}"''',
    )
    script = replace_line(script, '-v "$paired:/paired:ro"', '-v "$paired:/paired:ro" -v "$events:/events:ro"')
    script = replace_line(script, "--kill-after=20s 1320s", "--kill-after=15s 390s")
    runner = replace_line(
        files["bench_probability_bound.py"],
        '    "no_arithmetic": Path("/paired/no_arithmetic.o"),\n    "no_score_read": Path("/paired/no_score_read.o"),\n',
        '    "skip_interior_events": Path("/events/skip_interior_events.o"),\n',
    )
    runner = replace_line(runner, "FLAGOS_PROBABILITY_BOUND", "FLAGOS_PREFILL_WAIT_BOUND")
    files.update({"bench_probability_bound.py": runner, "run.sh": script})
    prepare(REPLAY, 278, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "replay"))
    (build if parser.parse_args().stage == "build" else replay)()
