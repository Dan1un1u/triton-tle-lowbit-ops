"""Compare staged W4 weight layouts for 1024-token Ascend 910C Q and Gate."""

import argparse
import hashlib
import json
import math
import statistics
from importlib.metadata import version
from pathlib import Path

import numpy as np

from bench import _int_expectations, _mismatches, validate_device
from compile_diagnostics import describe
from prefill_data import repeat_case_rows
from projection_data import add_projection_weight_arguments, load_fixtures, load_site_weights, prepare_projection


STAGES = ("unpack", "cube", "dot", "full")


def variant_spec(text):
    if text == "resident":
        return text, "w4_resident", (64, 64, 128)
    try:
        layout, tile = text.split("/")
        bn, bk = map(int, tile.split(","))
        kind = {"row": "w4_stage_u8", "tile": "w4_tile_u8"}[layout]
    except (ValueError, KeyError) as error:
        raise argparse.ArgumentTypeError("Use resident, row/BN,BK or tile/BN,BK") from error
    if min(bn, bk) <= 0 or bn & (bn - 1) or bk & (bk - 1):
        raise argparse.ArgumentTypeError("BN and BK must be positive powers of two")
    return text, kind, (64, bn, bk)


def expected_scratch(case, projection):
    codes = case.weight_i8.T
    if projection.tiled_scratch:
        _, bn, bk = projection.cube_tile
        columns, width = case.weight_i8.shape
        codes = codes.reshape(width // bk, bk, columns // bn, bn).transpose(2, 0, 1, 3)
    return np.ascontiguousarray(codes)


def checked_replay(call, outputs, npu, repeats):
    graph, stream = npu.NPUGraph(), npu.Stream()
    with npu.stream(stream):
        call()
    stream.synchronize()
    with npu.graph(graph, stream=stream):
        for _ in range(repeats):
            call()
    for tensor, expected in outputs.values():
        tensor.fill_(int(expected.flat[0] == 0))
    npu.synchronize()
    graph.replay()
    npu.synchronize()
    checks = {
        name: _mismatches(tensor.cpu().numpy(), expected, name)
        for name, (tensor, expected) in outputs.items()
    }
    if any(checks.values()):
        raise RuntimeError(f"Graph replay did not reproduce reference values: {checks}")
    return graph, checks


def measure_stage(projections, case, scratch, stage, npu, args):
    calls, outputs = {}, {}
    for name, projection in projections.items():
        if stage == "unpack" and not projection.staged:
            continue
        calls[name] = {"unpack": projection.call_unpack, "cube": projection.call_cube,
                       "dot": projection.call_dot, "full": projection.call}[stage]
        buffers = projection.buffers["irq"]
        if stage == "full":
            fields = {**_int_expectations(case, "irq"), "u8": case.fixed_expected_u8}
        elif stage == "unpack":
            fields = {}
        else:
            fields = {"raw_dot": case.raw_dot}
        outputs[name] = {field: (buffers[field], value) for field, value in fields.items()}
        if projection.staged and stage in {"unpack", "dot"}:
            outputs[name]["scratch"] = projection.decoded_scratch, scratch[name]
        for _ in range(args.warmup):
            calls[name]()
        npu.synchronize()

    timings = {}
    names = tuple(calls)
    for mode in args.timing:
        if not names:
            continue
        print(f"  {stage}/{mode}", flush=True)
        graphs, checks = {}, {}
        if mode == "graph":
            for name in names:
                graphs[name], checks[name] = checked_replay(calls[name], outputs[name], npu, args.calls)
        durations = {name: [] for name in names}
        for sample in range(args.samples):
            offset = sample % len(names)
            for name in names[offset:] + names[:offset]:
                start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
                npu.synchronize()
                start.record()
                if mode == "graph":
                    graphs[name].replay()
                else:
                    for _ in range(args.calls):
                        calls[name]()
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end) * 1000 / args.calls
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise RuntimeError(f"Invalid NPU event value for {name}: {elapsed}")
                durations[name].append(elapsed)
        timings[mode] = {}
        for name, values in durations.items():
            median = statistics.median(values)
            timings[mode][name] = {"median_us": median, "samples_us": values}
            if name in checks:
                timings[mode][name]["graph_replay_mismatches"] = checks[name]
            print(f"    {name} {median:.3f} us", flush=True)
    return timings


def run_site(case, args, device, npu):
    from layout_device import LayoutProjection

    site = case.fixture.site
    print(f"{site} M1024 N{case.weight_i8.shape[0]}", flush=True)
    report = {
        "site": site, "rows": 1024, "source_rows": 64, "projection_width": case.weight_i8.shape[0],
        "fixture_sha256": hashlib.sha256(case.fixture.path.read_bytes()).hexdigest(),
        "reference": {"raw_dot_sha256": hashlib.sha256(case.raw_dot).hexdigest(),
                      "u8_sha256": hashlib.sha256(case.fixed_expected_u8).hexdigest()},
        "paths": {},
    }
    projections, scratch = {}, {}
    for name, kind, tile in args.paths:
        print(f"  Checking {name}", flush=True)
        try:
            projection = LayoutProjection(case, kind, device=device, unpack_tile=tile)
            projection.call()
            actual = projection.result("irq")
            validation = validate_device({"irq": actual}, case)["irq"]
            if not validation["passed"]:
                raise RuntimeError(f"Integer validation failed for {name}: {validation}")
            compiler = {"cube": describe(projection.call_cube())}
            scratch_mismatches = None
            if projection.staged:
                expected = expected_scratch(case, projection)
                compiler["unpack"] = describe(projection.call_unpack())
                scratch_mismatches = _mismatches(projection.decoded_scratch.cpu().numpy(), expected, "scratch")
                if scratch_mismatches:
                    raise RuntimeError(f"Packed decode has {scratch_mismatches} weight-code differences")
                scratch[name] = expected
            projections[name] = projection
            report["paths"][name] = {
                "passed": True, "weight": projection.weight_metadata(), "compiler": compiler,
                "scratch_mismatches": scratch_mismatches, "validation": validation,
                "computed": {"raw_dot_sha256": hashlib.sha256(actual["raw_dot"]).hexdigest(),
                             "u8_sha256": hashlib.sha256(actual["u8"]).hexdigest()},
            }
            print(f"  {name} bitwise PASS", flush=True)
        except Exception as error:
            if not args.allow_failures:
                raise
            report["paths"][name] = {"passed": False, "error": str(error)[-6000:]}
            details = [line.strip() for line in str(error).splitlines() if "error:" in line]
            why = next((line for line in details if "overflow" in line), details[0] if details else str(error))
            print(f"  {name} FAIL {why[:250]}", flush=True)
    report["timing"] = {
        stage: measure_stage(projections, case, scratch, stage, npu, args) for stage in args.stages
    }
    report["passed"] = bool(projections) and all(value["passed"] for value in report["paths"].values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True)
    add_projection_weight_arguments(parser)
    parser.add_argument("--paths", type=variant_spec, nargs="+", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--calls", type=int, default=96)
    parser.add_argument("--timing", choices=("stream", "graph"), nargs="+", default=("stream", "graph"))
    parser.add_argument("--stages", choices=STAGES, nargs="+", default=STAGES)
    parser.add_argument("--allow-failures", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.calls) < 1:
        parser.error("Warmup, samples and calls must be positive")
    if len({name for name, _, _ in args.paths}) != len(args.paths):
        parser.error("Paths must be unique")

    import torch
    import torch_npu
    import triton

    device = f"npu:{args.device}"
    torch.npu.set_device(device)
    fixtures = load_fixtures(args.fixtures)
    weights = load_site_weights(args)
    refs = prepare_projection(fixtures, weights, weight_bits=4)
    report = {
        "settings": {"warmup": args.warmup, "samples": args.samples, "calls_per_sample": args.calls,
                     "stages": args.stages, "timing": args.timing, "units": "microseconds per call"},
        "environment": {"device_name": torch.npu.get_device_name(args.device), "device": device,
                        "torch_npu": str(torch_npu.__version__), "triton": str(triton.__version__),
                        "flagtree": version("flagtree")},
        "cases": [],
    }
    for site in ("input", "post_attention"):
        case = repeat_case_rows(refs[site, 64], 1024)
        report["cases"].append(run_site(case, args, device, torch.npu))
    report["passed"] = all(case["passed"] for case in report["cases"])
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"{'PASS' if report['passed'] else 'FAIL'} | {args.output}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
