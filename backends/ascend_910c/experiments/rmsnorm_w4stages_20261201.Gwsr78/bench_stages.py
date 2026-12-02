"""Measure independent graph-replay stages in the 910C W4A8 path."""

import argparse
import hashlib
import json
import math
import statistics
from importlib.metadata import version
from pathlib import Path

from bench import _int_expectations, _mismatches, validate_device
from bench_layout import checked_replay, expected_scratch
from prefill_data import repeat_case_rows
from projection_data import add_projection_weight_arguments, load_fixtures, load_site_weights, prepare_projection
from stage_device import stage_pipeline_class


def measure_graphs(calls, outputs, npu, args):
    graphs, checks = {}, {}
    names = tuple(calls)
    for name, call in calls.items():
        for _ in range(args.warmup):
            call()
        npu.synchronize()
        graphs[name], checks[name] = checked_replay(call, outputs[name], npu, args.calls)
    samples = {name: [] for name in names}
    for repeat in range(args.samples):
        offset = repeat % len(names)
        for name in names[offset:] + names[:offset]:
            start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
            npu.synchronize()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            elapsed = float(start.elapsed_time(end)) * 1000 / args.calls
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError(f"Invalid NPU event latency for {name}: {elapsed}")
            samples[name].append(elapsed)
    return {
        name: {"median_us": statistics.median(values), "samples_us": values,
               "graph_replay_mismatches": checks[name]}
        for name, values in samples.items()
    }


def run_case(case, device, args, npu, projection_type):
    rows = case.fixture.residual.shape[0]
    phase = "decode" if rows == 1 else "prefill"
    print(f"{case.fixture.site} {phase} M{rows} N{case.weight_i8.shape[0]}", flush=True)
    expected = {**_int_expectations(case, "irq"), "u8": case.fixed_expected_u8}
    report = {
        "site": case.fixture.site, "phase": phase, "rows": rows, "source_rows": 1 if rows == 1 else 64,
        "projection_width": case.weight_i8.shape[0],
        "fixture_sha256": hashlib.sha256(case.fixture.path.read_bytes()).hexdigest(),
        "reference_sha256": {key: hashlib.sha256(expected[key]).hexdigest() for key in ("raw_dot", "u8")},
        "paths": {},
    }
    calls, outputs = {}, {}
    for path, fused in (("unfused", False), ("rms_fused", True)):
        projection = projection_type(case, fused, "staged", device)
        projection.call()
        results = projection.result("irq")
        accuracy = validate_device({"irq": results}, case)["irq"]
        if not accuracy["passed"]:
            raise RuntimeError(f"{path} differs from reference: {accuracy}")
        scratch = expected_scratch(case, projection)
        if _mismatches(projection.decoded_scratch.cpu().numpy(), scratch, "decoded scratch"):
            raise RuntimeError(f"{path} decoded W4 differs from reference")
        all_fields = {key: (projection.buffers["irq"][key], value) for key, value in expected.items()}
        all_fields["decoded_scratch"] = projection.decoded_scratch, scratch
        plans = {
            "front": (projection.call_front, ("signed_input", "square_sum", "rho_q16"), 1 if fused else 2),
            "unpack": (projection.call_unpack_only, ("decoded_scratch",), 1),
            "cube": (projection.call_cube_only, ("raw_dot",), 1),
            "projection": (projection.call_dot, ("decoded_scratch", "raw_dot"), 2),
            "epilogue": (projection.call_epilogue, ("u8",), 1),
            "full": (projection.call, tuple(all_fields), 4 if fused else 5),
        }
        if not fused:
            plans.update(
                quantize=(projection.call_quantize_only, ("signed_input",), 1),
                reciprocal_rms=(projection.call_rho_only, ("square_sum", "rho_q16"), 1),
            )
        for name, (call, fields, _) in plans.items():
            calls[path, name] = call
            outputs[path, name] = {key: all_fields[key] for key in fields}
        report["paths"][path] = {
            "weight": projection.weight_metadata(), "correctness": accuracy,
            "computed_sha256": {key: hashlib.sha256(results[key]).hexdigest() for key in ("raw_dot", "u8")},
            "kernel_launches": {name: item[2] for name, item in plans.items()},
            "graph": {},
        }
    for (path, stage), sample in measure_graphs(calls, outputs, npu, args).items():
        report["paths"][path]["graph"][stage] = sample
        print(f"  {path} {stage} {sample['median_us']:.3f} us", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True)
    add_projection_weight_arguments(parser)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--calls", type=int, default=96)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.calls) < 1:
        parser.error("Warmup, samples and calls must be positive")

    import torch
    import torch_npu
    import triton

    npu = torch.npu
    device = f"npu:{args.device}"
    npu.set_device(device)
    projection_type = stage_pipeline_class()
    refs = prepare_projection(load_fixtures(args.fixtures), load_site_weights(args), weight_bits=4)
    report = {
        "passed": True,
        "environment": {"device": args.device, "device_name": npu.get_device_name(args.device),
                        "torch_npu": str(torch_npu.__version__), "triton": str(triton.__version__),
                        "flagtree": version("flagtree")},
        "settings": {"timing": "graph", "unit": "microseconds per call", "warmup": args.warmup,
                     "samples": args.samples, "calls_per_sample": args.calls},
        "stage_scope": {
            "quantize": "FP32 residual to signed A8",
            "reciprocal_rms": "signed A8 to integer square sum and Q16 reciprocal RMS",
            "front": "FP32 residual to signed A8, square sum and Q16 reciprocal RMS",
            "unpack": "packed W4 to contiguous INT8 Cube-weight scratch",
            "cube": "prepared signed A8 and INT8 weights to INT32 dot products",
            "projection": "W4 unpack and Cube measured together",
            "epilogue": "INT32 dot products and Q16 reciprocal RMS to projected U8",
            "full": "device-resident FP32 residual to device-written U8",
        },
        "cases": [],
    }
    for source_rows in (64, 1):
        for site in ("input", "post_attention"):
            case = refs[site, source_rows]
            if source_rows == 64:
                case = repeat_case_rows(case, 1024)
            report["cases"].append(run_case(case, device, args, npu, projection_type))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"PASS | {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
