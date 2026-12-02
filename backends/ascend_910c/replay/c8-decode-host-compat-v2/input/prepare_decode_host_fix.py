"""A/B static FIA argument reuse and worker affinity against the retained graph."""

from pathlib import Path
import shutil
import sys

from prepare_fixed_decode_run import C8, quant_launcher, replace


METHODS = '''
    def flagos_install_host_decode_test(self):
        from decode_host_compat import HostDecodeTest

        self.flagos_host_decode = HostDecodeTest(self)
        return self.rank

    def flagos_select_host_decode_test(self, mode):
        return self.flagos_host_decode.select(mode)

    def flagos_host_decode_status(self):
        return self.flagos_host_decode.status()

    def flagos_host_update_trace(self, enable):
        return self.flagos_host_decode.profile(enable)

'''

BODY = '''
    enable(engine, "flagos_install_host_decode_test")
    get_test_workers("verify")
    checked = run(candidate, "decode-host-argument-reference")
    proof = get_workers(engine, "flagos_host_decode_status")
    assert sorted(x["rank"] for x in proof) == [0, 1]
    assert all(x["graph_calls"] == OUTPUT_TOKENS - 1
               and x["verified_layers"] == (OUTPUT_TOKENS - 1) * LAYERS for x in proof), proof
    report["arg_reference"] = proof
    report["arg_reference_token_sha256"] = checked["output_token_sha256"]
    report["host_modes"] = ["stock", "arg_cache", "rank_affinity"]
    modes = tuple(report["host_modes"])
    replay = FixedRequestReplay(engine, config)
    report["trajectory_sha256"] = replay.sha256
    fixed = True

    def call(mode, label):
        state = get_test_workers(mode)
        # Telemetry stays outside the wall-clock code in one_request().
        if fixed:
            enable(engine, "flagos_begin_fixed_decode")
        row = run(candidate, label)
        if fixed:
            replaced = get_workers(engine, "flagos_finish_fixed_decode")
            assert sorted(x["rank"] for x in replaced) == [0, 1]
            count = {x["replaced"] for x in replaced}
            assert OUTPUT_TOKENS in count and count <= {0, OUTPUT_TOKENS}
            assert row["output_token_sha256"] == replay.sha256
        else:
            replaced = []
        end = sorted(get_workers(engine, "flagos_host_decode_status"), key=lambda x: x["rank"])
        for i, (before, after) in enumerate(zip(state, end, strict=True)):
            assert before["rank"] == i == after["rank"]
            assert after["graph_calls"] - before["graph_calls"] == (127 if mode == "arg_cache" else 0)
            assert after["active"] == before["active"]
        return metrics(row) | {"fixed_decode_workers": replaced, "host_workers": end}

    for rep in range(warmups):
        for mode in (modes if rep % 2 == 0 else modes[::-1]):
            report["warmups"].append(dict(variant=mode, **call(mode, f"decode-fix-warm-{mode}-{rep}")))
    series = (modes, modes[::-1], modes[1:] + modes[:1],
              modes[1::-1] + modes[2:], modes[2:] + modes[:2], modes[:1] + modes[:0:-1])
    assert len(set(series)) == 6
    for target, count in (("samples", rounds), ("natural", 6)):
        fixed = target == "samples"
        report[target] = []
        for i in range(count):
            order = series[i % len(series)]
            pair = dict(order=order)
            for mode in order:
                pair[mode] = call(mode, f"decode-fix-{target}-{mode}-{i}")
            report[target].append(pair)
            print("FLAGOS_DECODE_COMPAT_PAIR", target, i,
                  {mode: round(pair[mode]["decode_s"] * 1000, 3) for mode in order}, flush=True)
            write(output, report)

    report["host_profiles"] = {}
    for mode in modes:
        samples = []
        for i in range(2):
            get_test_workers(mode)
            enable(engine, "flagos_host_update_trace", True)
            enable(engine, "flagos_start_decode_telemetry", False)
            row = call(mode, f"decode-host-profile-{mode}-{i}")
            workers = get_workers(engine, "flagos_finish_decode_telemetry")
            trace = engine.collective_rpc("flagos_host_update_trace", timeout=90, args=(False,))
            assert sorted(x["rank"] for x in workers) == sorted(x["rank"] for x in trace) == [0, 1]
            assert all(len(x["steps"]) == OUTPUT_TOKENS - 1 for x in workers)
            samples.append(dict(request=row, graph=trace, device=workers))
            print("FLAGOS_DECODE_COMPAT_PROFILE", mode, i, round(row["decode_s"] * 1000, 3), flush=True)
        report["host_profiles"][mode] = samples
        write(output, report)
    get_test_workers("stock")
'''


def bench(source):
    marker = "class C8ExperimentWorker(Profile32KWorker):"
    source = replace(source, marker, "from fixed_decode_verify import FixedRequestReplay, FixedRequestWorker\n\n\n"
                     "class C8ExperimentWorker(FixedRequestWorker, Profile32KWorker):" + METHODS)
    source = replace(source, '    report["prefill_variants"] = arms\n',
                     '    report["prefill_variants"] = arms\n    report["prefill_down_binary"] = active_down\n')
    start = source.index("    for i in range(warmups):")
    end = source.index('    report["completed"] = True', start)
    helpers = """
    def get_test_workers(mode):
        value = engine.collective_rpc("flagos_select_host_decode_test", timeout=60, args=(mode,))
        return sorted(value, key=lambda x: x["rank"])

"""
    return source[:start] + helpers + BODY + "\n" + source[end:]


def main(root, output):
    provided = output / "input"
    target = output / "w8a8-input"
    shutil.copytree(root / C8 / "input", target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (output / "w8a8").mkdir()
    (output / "trajectory").mkdir()
    shutil.copyfile(root / "c8-fixed-decode-verify-v1/trajectory/trajectory.json",
                    output / "trajectory/trajectory.json")
    for item in ("fixed_decode_tokens.py", "fixed_decode_verify.py", "decode_host_compat.py"):
        shutil.copyfile(provided / item, target / item)
    script = target / "run.sh"
    script.write_text(quant_launcher(script.read_text(), output.name))
    script = target / "bench_c8_vllm_32k.py"
    source = bench(script.read_text())
    compile(source, str(script), "exec")
    script.write_text(source)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
