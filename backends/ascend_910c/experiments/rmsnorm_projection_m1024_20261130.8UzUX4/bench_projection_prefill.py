"""Benchmark 1024-token RMSNorm to Q/Gate projection on Ascend 910C."""

import argparse
import hashlib
import json
import statistics
from importlib.metadata import version
from pathlib import Path

import numpy as np

from bench import _cpu_checks, _int_expectations, _mismatches, _u8_delta, validate_device
from prefill_data import repeat_case_rows
from projection_data import add_projection_weight_arguments, load_fixtures, load_site_weights, prepare_projection


SOURCE_ROWS = 64
PATHS = {
    "fp32": (4, "fp32"),
    "w4a8_exact": (4, "exact"),
    "w4a8_irq": (4, "irq"),
    "w8a8_irq": (8, "irq"),
}


def capture_calls(projection, scheme, npu, calls, expected):
    graph = npu.NPUGraph()
    stream = npu.Stream()
    with npu.stream(stream):
        projection.call(scheme)
    stream.synchronize()
    with npu.graph(graph, stream=stream):
        for _ in range(calls):
            projection.call(scheme)
    for field, values in expected.items():
        projection.buffers[scheme][field].fill_(int(values.flat[0] == 0))
    npu.synchronize()
    graph.replay()
    npu.synchronize()
    actual = projection.result(scheme)
    checks = {field: _mismatches(actual[field], values, field) for field, values in expected.items()}
    if any(checks.values()):
        raise RuntimeError(f"{scheme} graph replay has mismatches: {checks}")
    return graph, checks


def measure(projections, expected, npu, args):
    names = tuple(PATHS)
    for bits, scheme in PATHS.values():
        for _ in range(args.warmup):
            projections[bits].call(scheme)
        npu.synchronize()

    report = {}
    for mode in args.timing:
        print(f"  Measuring {mode}", flush=True)
        graphs = {}
        checks = {}
        if mode == "graph":
            for name, (bits, scheme) in PATHS.items():
                graphs[name], checks[name] = capture_calls(
                    projections[bits], scheme, npu, args.calls, expected[name],
                )
        values = {name: [] for name in names}
        for sample in range(args.samples):
            offset = sample % len(names)
            for name in names[offset:] + names[:offset]:
                bits, scheme = PATHS[name]
                start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
                npu.synchronize()
                start.record()
                if mode == "graph":
                    graphs[name].replay()
                else:
                    for _ in range(args.calls):
                        projections[bits].call(scheme)
                end.record()
                end.synchronize()
                per_call = float(start.elapsed_time(end)) * 1000 / args.calls
                if not np.isfinite(per_call) or per_call <= 0:
                    raise RuntimeError(f"{mode} {name}: invalid event latency {per_call}")
                values[name].append(per_call)
        report[mode] = {
            "paths": {
                name: {"median_us": statistics.median(t), "min_us": min(t), "event_samples_us": t}
                for name, t in values.items()
            },
            "graph_replay_mismatches": checks,
        }
        for name, metrics in report[mode]["paths"].items():
            print(f"    {name}: {metrics['median_us']:.3f} µs per call", flush=True)
    return report


def run_site(base, device, npu, args):
    from kernels import DeviceProjection, projection_tiles, w4_projection_tiles

    cases = {bits: repeat_case_rows(case, args.rows) for bits, case in base.items()}
    case = cases[4]
    wide = cases[8]
    fixture = case.fixture
    if (case.output_scale, case.output_zero) != (wide.output_scale, wide.output_zero):
        raise ValueError("W4 and W8 must share the same U8 output grid")
    if not np.array_equal(case.float_reference, wide.float_reference):
        raise ValueError("W4 and W8 must share the same unquantized FP32 reference")
    print(f"{fixture.site} M{args.rows} N{case.weight_i8.shape[0]}", flush=True)
    projections = {
        bits: DeviceProjection(value, device=device, integer_only=(bits == 8))
        for bits, value in cases.items()
    }
    validation = {}
    expected = {}
    for name, (bits, scheme) in PATHS.items():
        projection = projections[bits]
        projection.call(scheme)
        actual = projection.result(scheme)
        validation[name] = validate_device({scheme: actual}, cases[bits])[scheme]
        fields = {"u8": actual["u8"]}
        if scheme != "fp32":
            fields.update(_int_expectations(cases[bits], scheme))
        expected[name] = fields
        print(f"  {name}: {validation[name]}", flush=True)

    exact_rho = np.sqrt(fixture.residual.shape[1] / (
        fixture.square_sum.astype(np.float64)
        + float(fixture.eps) * fixture.residual.shape[1] / float(fixture.input_scale) ** 2
    ))
    rho_error = np.abs(case.reciprocal_q16.astype(np.float64) / 65536 - exact_rho) / exact_rho
    cpu_checks = {str(bits): _cpu_checks(value) for bits, value in base.items()}
    return {
        "site": fixture.site,
        "rows": args.rows,
        "source_rows": SOURCE_ROWS,
        "fixture_repeats": args.rows // SOURCE_ROWS,
        "fixture_sha256": hashlib.sha256(fixture.path.read_bytes()).hexdigest(),
        "hidden_width": fixture.residual.shape[1],
        "projection_width": case.weight_i8.shape[0],
        "output_grid": {"scale": float(case.output_scale), "zero_point": case.output_zero},
        "weights": {
            "w4_packed_bytes": case.weight_packed.nbytes,
            "w4_packed_sha256": hashlib.sha256(case.weight_packed).hexdigest(),
            "w8_bytes": wide.weight_i8.nbytes,
            "w4_cube_tile": w4_projection_tiles(args.rows),
            "w8_cube_tile": projection_tiles(args.rows, case.weight_i8.shape[0]),
        },
        "reference_checks": cpu_checks,
        "validation": validation,
        "irq_vs_exact_w4_u8": _u8_delta(expected["w4a8_irq"]["u8"], expected["w4a8_exact"]["u8"]),
        "rho_q16_relative_error_vs_direct": {"mean": float(rho_error.mean()), "max": float(rho_error.max())},
        "timing": measure(projections, expected, npu, args),
        "passed": all(metric["passed"] for metric in validation.values())
        and not any(any(checks.values()) for checks in cpu_checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True)
    add_projection_weight_arguments(parser)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--calls", type=int, default=96)
    parser.add_argument("--timing", nargs="+", choices=("stream", "graph"), default=("stream", "graph"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rows < SOURCE_ROWS or args.rows % SOURCE_ROWS or min(args.warmup, args.samples, args.calls) < 1:
        parser.error("Rows must be a positive multiple of 64 and measurement counts must be positive")

    import torch
    import torch_npu
    import triton

    npu = torch.npu
    device = f"npu:{args.device}"
    npu.set_device(device)
    npu.matmul.allow_hf32 = False
    fixtures = load_fixtures(args.fixtures)
    weights = load_site_weights(args)
    weight_hashes = {}
    for label, path in (("input", args.input_weight), ("post", args.post_weight)):
        with path.open("rb") as source:
            weight_hashes[label] = hashlib.file_digest(source, "sha256").hexdigest()
    print("Preparing folded weights and CPU references", flush=True)
    base = {bits: prepare_projection(fixtures, weights, weight_bits=bits) for bits in (4, 8)}
    report = {
        "environment": {
            "device": device, "device_name": npu.get_device_name(args.device),
            "torch": str(torch.__version__), "torch_npu": str(torch_npu.__version__),
            "triton": str(triton.__version__), "flagtree": version("flagtree"),
            "hf32": bool(npu.matmul.allow_hf32),
            "warmup": args.warmup, "samples": args.samples, "calls_per_sample": args.calls,
            "timing_scope": "device-resident FP32 residual to device-resident projection U8",
            "input_weight_sha256": weight_hashes["input"],
            "post_weight_sha256": weight_hashes["post"],
        },
        "cases": [],
    }
    for site in weights:
        site_cases = {bits: cases[site, SOURCE_ROWS] for bits, cases in base.items()}
        report["cases"].append(run_site(site_cases, device, npu, args))
    report["passed"] = bool(report["cases"]) and all(case["passed"] for case in report["cases"])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{'PASS' if report['passed'] else 'FAIL'} | {args.output}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
