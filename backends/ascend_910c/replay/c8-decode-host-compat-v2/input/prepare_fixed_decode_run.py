"""Prepare private copies of the two historically measured serving runners."""

from pathlib import Path
import shutil
import sys


BASIS = "profile-32k-bf16-chunk32k-sync-dispatch-v1"
C8 = "c8-live-native-rope-ab-v1"


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new, 1)


def bf16_launcher(source, stage):
    source = replace(source, f"name={BASIS}\n", f"name={stage}-bf16-$FLAGOS_FIXED_PHASE\n")
    source = replace(source, 'input="$root/$name-input"', f'input="$root/{stage}/bf16-input"')
    source = replace(source, 'output="$root/$name"', f'output="$root/{stage}/bf16-$FLAGOS_FIXED_PHASE"')
    mount = f'    -v "$root/{stage}/trajectory:/fixed-trajectory:$FLAGOS_FIXED_ACCESS" '
    source = replace(source, '    -v "$input:/variant:ro"', mount + '-v "$input:/variant:ro"')
    source = replace(source, '    -e FLAGOS_DECODE_ARM=bf16', '    -e FLAGOS_FIXED_PHASE -e FLAGOS_DECODE_ARM=bf16')
    return replace(source, "bench_bf16.py /result/bf16.json --rounds 8",
                   'bench_fixed_decode_bf16.py /result/bf16.json "$FLAGOS_FIXED_PHASE"')


def quant_launcher(source, stage):
    source = replace(source, f"name={C8}\n", f"name={stage}\n")
    source = replace(source, 'input="$root/$name/input"', 'input="$root/$name/w8a8-input"')
    source = replace(source, 'output="$root/$name"', 'output="$root/$name/w8a8"')
    return replace(source, '    -v "$input:/mid-ab:ro"',
                   '    -v "$root/$name/trajectory:/fixed-trajectory:ro" -v "$input:/mid-ab:ro"')


def quant_bench(source):
    source = replace(source, "class C8ExperimentWorker(Profile32KWorker):",
                     "from fixed_decode_verify import FixedRequestReplay, FixedRequestWorker\n\n\n"
                     "class C8ExperimentWorker(FixedRequestWorker, Profile32KWorker):")
    source = replace(source, "    requests = 0", "    requests = 0\n    replay = None\n    force_tokens = False")
    anchor, = (line for line in source.splitlines() if "row, _ = one_request" in line)
    source = replace(source, anchor, """        def call():
    """ + anchor.replace("row, _ =", "return") + """
        if force_tokens:
            row, _ = replay.call(call)
        else:
            row, _ = call()
            row["fixed_decode_workers"] = []
""".rstrip())
    source = replace(source, '"gate_half_workers", "qkv_workers")}',
                     '"gate_half_workers", "qkv_workers", "fixed_decode_workers")}')
    source = replace(source, '    report["prefill_variants"] = arms\n',
                     '    report["prefill_variants"] = arms\n    report["prefill_down_binary"] = active_down\n')
    anchor = "    for i in range(warmups):"
    source = replace(source, anchor, """    replay = FixedRequestReplay(engine, config)
    report["trajectory_sha256"] = replay.sha256
    force_tokens = True
""" + anchor)
    begin = source.index('    report["device_traces"] = {}')
    done = source.index('    report["completed"] = True', begin)
    natural = """    force_tokens = False
    report["natural"] = []
    for i in range(6):
        order = arms if i % 2 == 0 else arms[::-1]
        pair = dict(order=order)
        for mode in order:
            row = run(mode, f"decode-natural-{mode}-{i}")
            pair[mode] = metrics(row) | {"shared_counts": [s["shared_counts"] for s in row["attention_workers"]]}
        report["natural"].append(pair)
        write(output, report)
    report["natural_medians_by_arm"] = {
        mode: medians([pair[mode] for pair in report["natural"]]) for mode in arms
    }

"""
    return source[:begin] + natural + source[done:]


def main(root, output):
    stage = output.name
    provided = output / "input"
    bf16 = output / "bf16-input"
    quant = output / "w8a8-input"
    bf16.mkdir()
    (output / "w8a8").mkdir()
    (output / "trajectory").mkdir()
    old = root / f"{BASIS}-input"
    shutil.copyfile(old / "e2e_bench_common.py", bf16 / "e2e_bench_common.py")
    (bf16 / "run.sh").write_text(bf16_launcher((old / "run.sh").read_text(), stage))
    shutil.copyfile(provided / "bench_fixed_decode_bf16.py", bf16 / "bench_fixed_decode_bf16.py")
    shutil.copytree(root / C8 / "input", quant,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for target in (bf16, quant):
        for file in ("fixed_decode_tokens.py", "fixed_decode_verify.py"):
            shutil.copyfile(provided / file, target / file)
    bench = quant / "bench_c8_vllm_32k.py"
    source = quant_bench(bench.read_text())
    compile(source, str(bench), "exec")
    bench.write_text(source)
    shell = quant / "run.sh"
    shell.write_text(quant_launcher(shell.read_text(), stage))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
