"""Measure Ascend W4 projection variants with the same RMSNorm and U8 epilogue."""

import argparse
from dataclasses import replace
import hashlib
import json
import math
import statistics
from importlib.metadata import version
from pathlib import Path
import traceback

import numpy as np

from bench import _int_expectations, _mismatches, validate_device
from prefill_data import repeat_case_rows
from projection_data import add_projection_weight_arguments, load_fixtures, load_site_weights, prepare_projection


KINDS = ("w4_original", "w4_resident", "w4_u8", "w4_u32", "w4_stage_u8", "w4_stage_u32", "w8")


def parse_path(value):
    fields = value.split("/")
    kind = fields[0]
    if kind not in KINDS or len(fields) > 3:
        raise argparse.ArgumentTypeError(f"Unknown path configuration: {value}")
    try:
        tile = tuple(map(int, fields[1].split(","))) if len(fields) >= 2 else None
        group = int(fields[2]) if len(fields) == 3 else 1
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use kind/M,N,K/group") from error
    if tile is not None and (len(tile) != 3 or min(tile) <= 0 or any(x & (x - 1) for x in tile)):
        raise argparse.ArgumentTypeError("M, N and K must be positive powers of two")
    if group < 1 or group & (group - 1):
        raise argparse.ArgumentTypeError("The M group must be a positive power of two")
    return value, kind, tile, group


def capture(projection, call, expected, npu, calls):
    graph, stream = npu.NPUGraph(), npu.Stream()
    with npu.stream(stream):
        call()
    stream.synchronize()
    with npu.graph(graph, stream=stream):
        for _ in range(calls):
            call()
    for field, values in expected.items():
        projection.buffers["irq"][field].fill_(int(values.flat[0] == 0))
    npu.synchronize()
    graph.replay()
    npu.synchronize()
    actual = projection.result("irq")
    differences = {name: _mismatches(actual[name], values, name) for name, values in expected.items()}
    if any(differences.values()):
        raise RuntimeError(f"Captured projection differs from reference: {differences}")
    return graph, differences


def time_stage(projections, expected, npu, stage, args):
    names = tuple(projections)
    calls = {
        name: projection.call_dot if stage == "dot" else projection.call
        for name, projection in projections.items()
    }
    for call in calls.values():
        for _ in range(args.warmup):
            call()
        npu.synchronize()
    result = {}
    for mode in args.timing:
        print(f"  {stage}/{mode} timed samples", flush=True)
        graphs = {}
        checks = {}
        if mode == "graph":
            for name in names:
                fields = expected[name] if stage == "full" else {"raw_dot": expected[name]["raw_dot"]}
                graphs[name], checks[name] = capture(projections[name], calls[name], fields, npu, args.calls)
        elapsed = {name: [] for name in names}
        for sample in range(args.samples):
            offset = sample % len(names)
            for name in names[offset:] + names[:offset]:
                start = npu.Event(enable_timing=True)
                end = npu.Event(enable_timing=True)
                npu.synchronize()
                start.record()
                if graphs:
                    graphs[name].replay()
                else:
                    for _ in range(args.calls):
                        calls[name]()
                end.record()
                end.synchronize()
                value = float(start.elapsed_time(end)) * 1000 / args.calls
                if not math.isfinite(value) or value <= 0:
                    raise RuntimeError(f"Invalid {name} latency: {value}")
                elapsed[name].append(value)
        result[mode] = {}
        for name, samples in elapsed.items():
            median = statistics.median(samples)
            print(f"    {name} {median:.3f} us", flush=True)
            result[mode][name] = {"median_us": median, "min_us": min(samples), "samples_us": samples}
            if name in checks:
                result[mode][name]["graph_replay_mismatches"] = checks[name]
    return result


def compiled_details(compiled, artifact_dir):
    try:
        from compile_diagnostics import describe
    except ModuleNotFoundError as error:
        if error.name != "compile_diagnostics":
            raise
        metadata = getattr(compiled, "metadata", None)
        return {"workspace_size": getattr(metadata, "workspace_size", None)}
    return describe(compiled, output_dir=artifact_dir)


def run_site(site, references, specs, args, device, npu):
    from device_opt import ProjectionVariant

    cases = {bits: repeat_case_rows(reference[site, 64], 1024) for bits, reference in references.items()}
    result = {"site": site, "rows": 1024, "source_rows": 64, "input_shape": [1024, 3072], "paths": {}}
    common = next(iter(cases.values()))
    result["projection_width"] = common.weight_i8.shape[0]
    result["fixture_sha256"] = hashlib.sha256(common.fixture.path.read_bytes()).hexdigest()
    result["output_grid"] = {"scale": float(common.output_scale), "zero_point": common.output_zero}
    print(f"{site} M1024 N{result['projection_width']}", flush=True)
    projections = {}
    expected = {}
    gold_hashes = {
        bits: {"raw_dot_sha256": hashlib.sha256(case.raw_dot).hexdigest(),
               "u8_sha256": hashlib.sha256(case.fixed_expected_u8).hexdigest()}
        for bits, case in cases.items()
    }
    result["reference_hashes"] = gold_hashes
    for name, kind, tile, group in specs:
        bits = 8 if kind == "w8" else 4
        case = cases[bits]
        try:
            options = {"word_vector": not args.static_u32} if kind.endswith("u32") else {}
            if args.pack_tile and kind.startswith("w4_stage_"):
                options["pack_tile"] = args.pack_tile
            projection = ProjectionVariant(case, kind, device, cube_tile=tile, m_group=group, **options)
            projection.call()
            check = validate_device({"irq": projection.result("irq")}, case)["irq"]
            if not check["passed"]:
                raise RuntimeError(f"Full path differs from CPU W{bits} reference: {check}")
            compiled = projection.call_dot()
            observed = projection.result("irq")
            dot_delta = _mismatches(observed["raw_dot"], case.raw_dot, "standalone raw dot")
            if dot_delta:
                raise RuntimeError(f"Standalone dot has {dot_delta} differences")
            artifact_dir = args.ir_dir / site / name.replace("/", "_") if args.ir_dir else None
            result["paths"][name] = {
                "passed": True, "weight": projection.weight_metadata(), "validation": check,
                "computed_hashes": {"raw_dot_sha256": hashlib.sha256(observed["raw_dot"]).hexdigest(),
                                    "u8_sha256": hashlib.sha256(observed["u8"]).hexdigest()},
                "standalone_dot_mismatches": dot_delta,
                "compiler": compiled_details(compiled, artifact_dir),
            }
            if kind.startswith("w4_stage_"):
                unpack_ir = artifact_dir / "unpack" if artifact_dir else None
                result["paths"][name]["unpack_compiler"] = compiled_details(projection.call_unpack(), unpack_ir)
            print(f"  {name} bitwise PASS", flush=True)
            projections[name] = projection
            expected[name] = {**_int_expectations(case, "irq"), "u8": case.fixed_expected_u8}
        except Exception as error:
            if not args.allow_failures:
                raise
            traceback.print_exc()
            result["paths"][name] = {"passed": False, "error": str(error)}
    if projections:
        result["timing"] = {stage: time_stage(projections, expected, npu, stage, args) for stage in args.stages}
    result["passed"] = bool(projections) and all(path["passed"] for path in result["paths"].values())
    return result


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True)
    add_projection_weight_arguments(parser)
    parser.add_argument("--paths", type=parse_path, nargs="+", required=True, metavar="KIND[/M,N,K[/GROUP]]")
    parser.add_argument("--sites", nargs="+", choices=("input", "post_attention"), default=("input", "post_attention"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--calls", type=int, default=96)
    parser.add_argument("--timing", nargs="+", choices=("stream", "graph"), default=("stream", "graph"))
    parser.add_argument("--stages", nargs="+", choices=("dot", "full"), default=("dot", "full"))
    parser.add_argument("--allow-failures", action="store_true")
    decoder = parser.add_mutually_exclusive_group()
    decoder.add_argument("--static-u32", action="store_true", default=True,
                         help="Use the validated constant-shift uint32 decoder (default)")
    decoder.add_argument("--experimental-flat-u32", dest="static_u32", action="store_false",
                         help="Try the flat byte decoder; can exceed the 910C compiler UB limit")
    parser.add_argument("--pack-tile", nargs=3, type=int, metavar=("M", "N", "K"), help="Separate decode tile for staged W4")
    parser.add_argument("--ir-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.calls) < 1:
        parser.error("Positive warmup, samples and calls are required")
    if args.pack_tile and (min(args.pack_tile) <= 0 or any(x & (x - 1) for x in args.pack_tile)):
        parser.error("Packed decode tile dimensions must be positive powers of two")
    names = [name for name, *_ in args.paths]
    if len(set(names)) != len(names):
        parser.error("Path configurations must be unique")

    import torch
    import torch_npu
    import triton

    npu = torch.npu
    device = f"npu:{args.device}"
    npu.set_device(device)
    fixtures = load_fixtures(args.fixtures)
    weights = load_site_weights(args)
    weight_hashes = {}
    for site, path in (("input", args.input_weight), ("post_attention", args.post_weight)):
        with path.open("rb") as source:
            weight_hashes[site] = hashlib.file_digest(source, "sha256").hexdigest()
    bits = {8 if kind == "w8" else 4 for _, kind, _, _ in args.paths}
    print("Preparing CPU references", flush=True)
    references = {value: prepare_projection(fixtures, weights, weight_bits=value) for value in sorted(bits)}
    report = {
        "environment": {
            "device": device, "device_name": npu.get_device_name(args.device),
            "torch": str(torch.__version__), "torch_npu": str(torch_npu.__version__),
            "triton": str(triton.__version__), "flagtree": version("flagtree"), "weight_hashes": weight_hashes,
        },
        "settings": {"warmup": args.warmup, "samples": args.samples, "calls_per_sample": args.calls,
                     "timing_modes": args.timing, "stages": args.stages, "timing_unit": "microseconds per call"},
        "cases": [],
    }
    for site in args.sites:
        report["cases"].append(run_site(site, references, args.paths, args, device, npu))
    report["passed"] = all(case["passed"] for case in report["cases"])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{'PASS' if report['passed'] else 'FAIL'} | {args.output}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(cli())
