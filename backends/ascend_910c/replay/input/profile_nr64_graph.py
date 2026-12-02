"""Separate NR64 launch overhead from steady-state Softmax on the NPU."""

import argparse
import csv
from pathlib import Path
from statistics import median

import torch
import torch_npu

from probe_nr64_prefix_bounds import ROWS, WIDTH, fixtures
from profile_av_qdq import digest, publish
from profile_nr64_fused_row import profile_phases
from profile_p_pack import timed_arms
from quant_attention import softmax
from quant_attention.reference import log2_softmax_reference, relative_l2
from quant_attention.tensors import dequantize_rows, quantize_rows


def build_graph(run, out, calls):
    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(calls):
            run()
    out.fill_(float("nan"))
    graph.replay()
    torch.npu.synchronize()
    return graph


def record_profile(root, name, func, calls):
    for attempt in range(1, 4):
        try:
            trace = profile_phases(root, f"{name}/try-{attempt}", func)
            break
        except ValueError:
            if attempt == 3:
                raise
    with (root / trace["csv"]).open() as handle:
        rows = [e for e in csv.DictReader(handle)
                if "softmax" in e["Name"].lower() or "_nr64_" in e["Name"]]
    assert len(rows) == 4 * calls, (name, calls, len(rows), trace["durations_us"])
    trace["recorded_softmax_kernels"] = len(rows)
    trace["kernel_median_us"] = median(float(e["Duration(us)"]) for e in rows)
    return trace


@torch.inference_mode()
def main(root):
    root.mkdir()
    source = digest(Path(softmax.__file__))
    assert source == "693337d66402391d1190fe2432b2eee9fc210ba9622d78277e2d78cfaf1fdf27"
    report = {"shape": [ROWS, WIDTH], "device": torch.npu.get_device_name(),
              "source_sha256": source, "cases": {}}

    for distribution, logits in fixtures():
        for bits in (4, 8):
            name = f"{distribution}-int{bits}"
            quant = quantize_rows(logits.to("npu"), bits)
            fp16 = dequantize_rows(quant).half()
            expected = {
                "tle": log2_softmax_reference(quant, nr64=True, output_dtype=torch.float16),
                "cann": fp16.float().softmax(-1).half(),
            }
            outputs = {kind: torch.empty_like(fp16) for kind in expected}
            providers = {
                "cann": lambda: torch.ops.aten._softmax.out(fp16, -1, False, out=outputs["cann"]),
                "tle": lambda: softmax.log2_softmax(quant, nr64=True, out=outputs["tle"]),
            }
            arms = {}
            counts = {}
            checks = {}
            for kind, func in providers.items():
                for calls in (0, 1, 16):
                    mode = "eager" if calls == 0 else f"aclgraph_{calls}"
                    key = f"{kind}_{mode}"
                    if calls == 0:
                        outputs[kind].fill_(float("nan"))
                        func()
                        arms[key] = func
                    else:
                        graph = build_graph(func, outputs[kind], calls)
                        arms[key] = graph.replay
                    counts[key] = max(1, calls)
                    error = relative_l2(outputs[kind], expected[kind])
                    assert error < .01, (kind, mode, error)
                    exact = torch.equal(outputs[kind], expected[kind])
                    assert kind != "tle" or exact, (kind, mode)
                    checks[key] = {"relative_l2": error, "bitwise_equal": exact}

            samples = timed_arms(arms, rounds=28)
            case = {"correctness": checks, "events_ms": samples,
                    "calls_per_event": counts, "profiles": {},
                    "event_median_us_per_call": {a: median(v) * 1000 / counts[a]
                                                 for a, v in samples.items()}}
            report["cases"][name] = case
            publish(root, report, "nr64_graph_timing", {"case": name, **case["event_median_us_per_call"]})
            if bits == 8 and distribution in ("normal", "broad"):
                for key in ("cann_eager", "tle_eager", "cann_aclgraph_16", "tle_aclgraph_16"):
                    case["profiles"][key] = record_profile(root, f"{name}/{key}", arms[key], counts[key])
                publish(root, report, "nr64_graph_profile", {"case": name})
            torch.npu.synchronize()
    publish(root, report, "nr64_graph_done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
