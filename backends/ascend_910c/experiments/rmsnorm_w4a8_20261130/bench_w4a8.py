"""Compare packed W4A8 and W8A8 IRQ projections on the same Ascend NPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from bench import (
    _cpu_checks,
    _int_expectations,
    _mismatches,
    _u8_delta,
    synthetic_weights,
    validate_device,
    verify_row_replay,
    weight_metadata,
)
from projection_data import (
    SITE_OUTPUT_WIDTHS,
    WIDTH,
    add_projection_weight_arguments,
    compare_projection,
    load_fixtures,
    load_site_weights,
    prepare_projection,
)


VARIANTS = {"w4a8": 4, "w8a8": 8}


def _snapshot(projection):
    return {name: np.asarray(array).copy() for name, array in projection.result("irq").items()}


def _capture(projection, case, npu, repeats):
    graph = npu.NPUGraph()
    stream = npu.Stream()
    with npu.stream(stream):
        projection.call("irq")
    stream.synchronize()
    expected = {**_int_expectations(case, "irq"), "u8": case.fixed_expected_u8}
    with npu.graph(graph, stream=stream):
        for _ in range(repeats):
            projection.call("irq")

    # Validate actual replay writes even if the first graph capture left
    # the same values in the execution buffers.
    for name, values in expected.items():
        sentinel = int(values.flat[0] == 0)
        projection.buffers["irq"][name].fill_(sentinel)
    npu.synchronize()
    graph.replay()
    npu.synchronize()
    replayed = projection.result("irq")
    mismatches = {
        name: _mismatches(replayed[name], values, name) for name, values in expected.items()
    }
    if any(mismatches.values()):
        raise RuntimeError(f"Captured IRQ projection failed the write check: {mismatches}")
    return graph, mismatches


def time_pair(projections, cases, npu, args):
    names = tuple(VARIANTS)
    samples_us = {name: [] for name in names}
    for name in names:
        for _ in range(args.warmup):
            projections[name].call("irq")
        npu.synchronize()

    graphs = {}
    capture_checks = {}
    if args.timing == "graph":
        for name in names:
            graphs[name], capture_checks[name] = _capture(
                projections[name], cases[name], npu, args.repeats,
            )

    for sample in range(args.samples):
        order = names if sample % 2 == 0 else names[::-1]
        for name in order:
            start = npu.Event(enable_timing=True)
            end = npu.Event(enable_timing=True)
            npu.synchronize()
            start.record()
            if graphs:
                graphs[name].replay()
            else:
                for _ in range(args.repeats):
                    projections[name].call("irq")
            end.record()
            end.synchronize()
            elapsed = float(start.elapsed_time(end)) * 1000.0 / args.repeats
            if not np.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError(f"{name}: invalid NPU event interval {elapsed}")
            samples_us[name].append(elapsed)

    timings = {
        name: {
            "median_us": statistics.median(values),
            "mean_us": statistics.mean(values),
            "min_us": min(values),
            "event_samples_us": values,
        }
        for name, values in samples_us.items()
    }
    ratios = [w8 / w4 for w4, w8 in zip(samples_us["w4a8"], samples_us["w8a8"])]
    return timings, capture_checks, {
        "w8_over_w4_median_latency": timings["w8a8"]["median_us"] / timings["w4a8"]["median_us"],
        "w8_over_w4_median_paired_ratio": statistics.median(ratios),
        "w8_over_w4_paired_ratios": ratios,
    }


def _weight_encoding(case):
    packed = case.weight_packed
    payload = case.weight_i8 if packed is None else packed
    return {
        "weight_bits": case.weight_bits,
        "payload_shape": list(payload.shape),
        "payload_bytes": payload.nbytes,
        "payload_sha256": hashlib.sha256(memoryview(payload).cast("B")).hexdigest(),
        "decoded_code_range": [int(case.weight_i8.min()), int(case.weight_i8.max())],
        "layout": "[K,N/2], even/odd output channels in low/high signed nibbles" if packed is not None
        else "[N,K], signed int8 CPU reference; device transposes to [K,N]",
    }


def _validate_common_grid(cases):
    narrow, wide = (cases[name] for name in VARIANTS)
    if narrow.weight_bits != 4 or wide.weight_bits != 8:
        raise ValueError("Expected separate W4 and W8 projection references")
    if (narrow.output_scale, narrow.output_zero) != (wide.output_scale, wide.output_zero):
        raise ValueError("The comparison requires a shared output U8 grid")
    if not np.array_equal(narrow.float_reference, wide.float_reference):
        raise ValueError("The comparison requires a shared FP32 projection reference")
    for name in ("signed_input", "reciprocal_q16"):
        if _mismatches(getattr(narrow, name), getattr(wide, name), name):
            raise ValueError(f"W4 and W8 must use the same {name}")
    if _mismatches(narrow.fixture.square_sum, wide.fixture.square_sum, "square_sum"):
        raise ValueError("W4 and W8 must use the same residual square sums")


def run_pair(cases, args, device_projection, npu, device):
    _validate_common_grid(cases)
    common = cases["w8a8"]
    fixture = common.fixture
    rows = fixture.residual.shape[0]
    report = {
        "fixture": fixture.path.name,
        "fixture_sha256": hashlib.sha256(fixture.path.read_bytes()).hexdigest(),
        "site": fixture.site,
        "rows": rows,
        "hidden_width": WIDTH,
        "projection_width": common.weight_i8.shape[0],
        "input_scale": float(fixture.input_scale),
        "input_zero": fixture.input_zero,
        "epsilon": float(fixture.eps),
        "eps_term_q8": common.eps_term_q8,
        "output_scale": float(common.output_scale),
        "output_zero": common.output_zero,
        "cpu_w4_vs_w8_u8": _u8_delta(cases["w4a8"].fixed_expected_u8, common.fixed_expected_u8),
        "variants": {},
    }
    for name, case in cases.items():
        metrics = compare_projection(case.fixed_expected_u8, case, expected_u8=case.fixed_expected_u8)
        checks = _cpu_checks(case)
        report["variants"][name] = {
            "weight_encoding": _weight_encoding(case),
            "cpu_check_mismatches": checks,
            "cpu_dequant_error_vs_fp32": {
                "mae": metrics["dequant_mae_vs_fp32"], "max_abs": metrics["dequant_max_abs_vs_fp32"],
            },
            "fixedpoint_abs_product_bound": case.fixedpoint_abs_product_bound,
            "passed": not any(checks.values()),
        }
    report["weight_payload_ratio_w8_over_w4"] = (
        report["variants"]["w8a8"]["weight_encoding"]["payload_bytes"]
        / report["variants"]["w4a8"]["weight_encoding"]["payload_bytes"]
    )
    print(f"{fixture.site} M{rows} N{report['projection_width']}", flush=True)
    if args.cpu_check_only:
        report["passed"] = all(metrics["passed"] for metrics in report["variants"].values())
        return report

    from kernels import projection_tiles, w4_projection_tiles

    tiles = {"w4a8": args.w4_cube_tile, "w8a8": args.w8_cube_tile}
    defaults = {
        "w4a8": w4_projection_tiles(rows),
        "w8a8": projection_tiles(rows, report["projection_width"]),
    }
    projections = {
        name: device_projection(
            case, device=device, epilogue_block=args.epilogue_block, cube_tile=tiles[name],
            integer_only=True,
        )
        for name, case in cases.items()
    }
    snapshots = {}
    for name, case in cases.items():
        projection = projections[name]
        projection.call("irq")
        snapshots[name] = _snapshot(projection)
        validation = validate_device({"irq": snapshots[name]}, case)["irq"]
        metrics = report["variants"][name]
        metrics["device_validation"] = validation
        metrics["passed"] &= validation["passed"]
        metrics["cube_tile"] = list(tiles[name] or defaults[name])

    report["device_w4_vs_w8_u8"] = _u8_delta(snapshots["w4a8"]["u8"], snapshots["w8a8"]["u8"])
    timing, capture_checks, ratios = time_pair(projections, cases, npu, args)
    for name, metrics in report["variants"].items():
        metrics["timing"] = timing[name]
        if name in capture_checks:
            metrics["graph_replay_mismatches"] = capture_checks[name]
        if rows == 64:
            checked = verify_row_replay(projections[name], {"irq": snapshots[name]}, cases[name])["irq"]
            metrics["same_rows_m64_vs_64_m1"] = checked
            metrics["passed"] &= checked["passed"]
        print(
            f"  {name}: {timing[name]['median_us']:.3f} us median, "
            f"dequant MAE {metrics['device_validation']['dequant_mae_vs_fp32']:.6g}, "
            f"pass={metrics['passed']}",
            flush=True,
        )
    report["latency_ratio"] = ratios
    report["passed"] = all(metrics["passed"] for metrics in report["variants"].values())
    return report


def _parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True)
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic test weights")
    parser.add_argument("--sites", choices=tuple(SITE_OUTPUT_WIDTHS), nargs="+", default=tuple(SITE_OUTPUT_WIDTHS))
    parser.add_argument("--rows", type=int, choices=(1, 64), nargs="+", default=(1, 64))
    parser.add_argument("--output", type=Path, default=Path("w4a8_results.json"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=40, help="Warm-up calls per variant")
    parser.add_argument("--samples", type=int, default=15, help="Paired timing intervals per fixture")
    parser.add_argument("--repeats", type=int, default=96, help="Pipeline calls per timing interval")
    parser.add_argument("--timing", choices=("stream", "graph"), default="stream")
    parser.add_argument("--w4-cube-tile", type=int, nargs=3, metavar=("M", "N", "K"))
    parser.add_argument("--w8-cube-tile", type=int, nargs=3, metavar=("M", "N", "K"))
    parser.add_argument("--epilogue-block", type=int)
    parser.add_argument("--cpu-check-only", action="store_true")
    add_projection_weight_arguments(parser, required=False)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.repeats) < 1:
        parser.error("--warmup, --samples and --repeats must be positive")
    for label, tile in (("w4", args.w4_cube_tile), ("w8", args.w8_cube_tile)):
        if tile and (
            any(size <= 0 or size & (size - 1) for size in tile)
            or tile[0] < 16 or tile[1] < 16 or tile[2] < 32 or WIDTH % tile[2] != 0
        ):
            parser.error(f"--{label}-cube-tile requires powers of two, M/N >= 16, K >= 32 dividing 3072")
    block = args.epilogue_block
    if block is not None and (block <= 0 or block & (block - 1)):
        parser.error("--epilogue-block must be a positive power of two")
    if args.synthetic and (args.input_weight or args.post_weight):
        parser.error("Choose either --synthetic or the two projection weight paths")
    if not args.synthetic and (args.input_weight is None or args.post_weight is None):
        parser.error("Supply both --input-weight and --post-weight, or use --synthetic")
    return args


def main():
    args = _parse_arguments()
    fixtures = load_fixtures(args.fixtures)
    weights = synthetic_weights() if args.synthetic else load_site_weights(args)
    reference = {
        name: prepare_projection(fixtures, weights, weight_bits=bits) for name, bits in VARIANTS.items()
    }
    metadata = {
        "backend": "CPU reference",
        "weights": weight_metadata(weights, args),
        "synthetic_weights": args.synthetic,
        "output_grid": "common FP32 projection min-max U8 grid per site, shared across both shapes and weight widths",
    }
    device_projection = npu = device = None
    if not args.cpu_check_only:
        import torch
        import torch_npu
        import triton
        from kernels import DeviceProjection

        device_projection = DeviceProjection
        npu = torch.npu
        device = f"npu:{args.device}"
        npu.set_device(device)
        try:
            flagtree_version = version("flagtree")
        except PackageNotFoundError:
            flagtree_version = None
        metadata.update(
            backend="Ascend Triton–TLE", device=device, device_name=npu.get_device_name(args.device),
            torch_version=str(torch.__version__), torch_npu_version=str(torch_npu.__version__),
            triton_version=str(triton.__version__), flagtree_version=flagtree_version,
            timing=args.timing,
            timing_scope="NPU event latency from FP32 residual to projected U8, per whole IRQ call",
            sample_orders=[list(VARIANTS), list(reversed(VARIANTS))],
            warmup_calls=args.warmup, paired_samples=args.samples, calls_per_sample=args.repeats,
            w4_projection="packed [K,N/2] INT4 loaded and unpacked inside the Triton Cube kernel",
            epilogue_block_override=args.epilogue_block,
        )
    report = {"environment": metadata, "cases": []}
    for key in fixtures:
        site, rows = key
        if site in args.sites and rows in args.rows:
            cases = {name: cases[key] for name, cases in reference.items()}
            report["cases"].append(run_pair(cases, args, device_projection, npu, device))
    report["passed"] = all(case["passed"] for case in report["cases"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{'PASS' if report['passed'] else 'FAIL'} | {args.output}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
