"""Validate and time RMSNorm through one full layer-0 projection on Ascend."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from projection_data import (
    MULTIPLIER_FRACTIONAL_BITS,
    SITE_OUTPUT_WIDTHS,
    SITE_WEIGHT_KEYS,
    WIDTH,
    add_projection_weight_arguments,
    compare_projection,
    load_fixtures,
    load_site_weights,
    prepare_projection,
)


SCHEMES = {
    "fp32": "FP32 residual RMSNorm, unfused gamma with floating projection weights, U8 output",
    "exact": "Affine U8 residual, gamma-folded INT8 MAC, FP32 reciprocal and requantization",
    "irq": "Affine U8 residual, gamma-folded INT8 MAC, integer reciprocal and requantization",
}
SYNTHETIC_SEEDS = {"input": 32107, "post_attention": 67813}
FP32_U8_TOLERANCE = 2


def synthetic_weights():
    return {
        site: np.random.default_rng(SYNTHETIC_SEEDS[site]).standard_normal(
            (out_width, WIDTH), dtype=np.float32,
        ) * np.float32(WIDTH**-0.5)
        for site, out_width in SITE_OUTPUT_WIDTHS.items()
    }


def weight_metadata(weights, args):
    metadata = {}
    for site, weight in weights.items():
        entry = {
            "shape_out_in": list(weight.shape),
            "loaded_fp32_sha256": hashlib.sha256(memoryview(weight).cast("B")).hexdigest(),
        }
        if args.synthetic:
            entry.update(source="deterministic synthetic", seed=SYNTHETIC_SEEDS[site])
        else:
            prefix = "input" if site == "input" else "post"
            path = getattr(args, f"{prefix}_weight")
            key = getattr(args, f"{prefix}_weight_key")
            if key is None and path.suffix.lower() == ".safetensors":
                key = SITE_WEIGHT_KEYS[site]
            entry.update(source=path.name, key=key, raw_dtype=getattr(args, f"{prefix}_weight_dtype"))
        metadata[site] = entry
    return metadata


def _require_array(array, expected, name):
    array = np.asarray(array)
    if array.shape != expected.shape or array.dtype != expected.dtype:
        raise ValueError(
            f"{name}: got {array.shape} {array.dtype}; expected {expected.shape} {expected.dtype}",
        )
    return array


def _mismatches(actual, expected, name):
    actual = _require_array(actual, expected, name)
    return int(np.count_nonzero(actual != expected))


def _u8_delta(actual, expected):
    actual = _require_array(actual, expected, "U8 projection output")
    delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    return {"mismatches": int(np.count_nonzero(delta)), "max_code_delta": int(delta.max())}


def _float_error(actual, expected, abs_tolerance):
    actual = _require_array(actual, expected, "FP32 projected values")
    finite = np.isfinite(actual)
    errors = np.abs(actual[finite].astype(np.float64) - expected[finite])
    metrics = {
        "nonfinite": int(np.count_nonzero(~finite)),
        "mae": float(errors.mean()) if errors.size else None,
        "max_abs": float(errors.max()) if errors.size else None,
        "absolute_tolerance": abs_tolerance,
    }
    return metrics, metrics["nonfinite"] == 0 and metrics["max_abs"] <= abs_tolerance


def _int_expectations(case, scheme):
    expected = {
        "signed_input": case.signed_input,
        "square_sum": case.fixture.square_sum,
        "raw_dot": case.raw_dot,
    }
    if scheme == "irq":
        expected["rho_q16"] = case.reciprocal_q16
    return expected


def _cpu_checks(case):
    fixture = case.fixture
    reconstructed_shadow = (case.signed_input.astype(np.int16) + 128).astype(np.uint8)
    centered = reconstructed_shadow.astype(np.int32) - fixture.input_zero
    # Independently re-evaluate sampled columns using explicit int64 products.
    n = case.weight_i8.shape[0]
    columns = [0, 17, n // 2, n - 1]
    products = case.signed_input[:, None, :].astype(np.int64) * case.weight_i8[columns][None, :, :]
    dot = products.sum(axis=2).astype(np.int32)
    return {
        "shadow": _mismatches(reconstructed_shadow, fixture.shadow, "CPU shadow"),
        "square_sum": _mismatches(
            (centered * centered).sum(axis=1, dtype=np.int32), fixture.square_sum, "CPU square sum",
        ),
        "sampled_raw_dot": _mismatches(dot, case.raw_dot[:, columns], "CPU sampled raw dot"),
    }


def validate_device(results, case):
    expected_u8 = {
        "fp32": case.float_expected_u8,
        "exact": case.expected_u8,
        "irq": case.fixed_expected_u8,
    }
    validation = {}
    for scheme, actual in results.items():
        tolerance = 0 if scheme == "irq" else FP32_U8_TOLERANCE
        metrics = compare_projection(actual["u8"], case, expected_u8=expected_u8[scheme])
        metrics["u8_tolerance_codes"] = tolerance
        passed = metrics["max_u8_delta"] <= tolerance
        if scheme == "fp32":
            abs_tolerance = float(case.output_scale) * FP32_U8_TOLERANCE
            metrics["projected_vs_cpu_fp32"], float_passed = _float_error(
                actual["projected"], case.float_reference, abs_tolerance,
            )
            passed &= float_passed
        else:
            integer = {
                name: _mismatches(actual[name], expected, name)
                for name, expected in _int_expectations(case, scheme).items()
            }
            metrics["integer_mismatches"] = integer
            passed &= not any(integer.values())
        metrics["passed"] = bool(passed)
        validation[scheme] = metrics
    return validation


def verify_row_replay(device_case, results, case):
    checks = {}
    for scheme, batch in results.items():
        device_case.call_rows(scheme)
        serial = device_case.result(scheme)
        metrics = {"u8": _u8_delta(serial["u8"], batch["u8"])}
        tolerance = 0 if scheme == "irq" else FP32_U8_TOLERANCE
        passed = metrics["u8"]["max_code_delta"] <= tolerance
        if scheme == "fp32":
            metrics["projected"], fp32_passed = _float_error(
                serial["projected"], batch["projected"], float(case.output_scale) * tolerance,
            )
            passed &= fp32_passed
        else:
            metrics["integer_mismatches"] = {
                name: _mismatches(serial[name], batch[name], name)
                for name in _int_expectations(case, scheme)
            }
            passed &= not any(metrics["integer_mismatches"].values())
        metrics["passed"] = bool(passed)
        checks[scheme] = metrics
    return checks


def _capture_calls(device_case, scheme, npu, repeats):
    captured = npu.NPUGraph()
    stream = npu.Stream()
    with npu.stream(stream):
        device_case.call(scheme)
    stream.synchronize()
    expected = device_case.result(scheme)["u8"]
    with npu.graph(captured, stream=stream):
        for _ in range(repeats):
            device_case.call(scheme)
    # Prove the capture contains an actual write to the intended output.
    device_case.buffers[scheme]["u8"].fill_(0)
    captured.replay()
    npu.synchronize()
    if not np.any(expected) or not np.array_equal(device_case.result(scheme)["u8"], expected):
        raise RuntimeError(f"{scheme}: capture replay failed the output write check")
    return captured


def time_device(device_case, npu, warmup, samples, repeats, clock):
    schemes = list(SCHEMES)
    timings = {scheme: [] for scheme in schemes}
    for scheme in schemes:
        for _ in range(warmup):
            device_case.call(scheme)
        npu.synchronize()
    graphs = {}
    if clock == "graph":
        for scheme in schemes:
            graphs[scheme] = _capture_calls(device_case, scheme, npu, repeats)

    for sample in range(samples):
        offset = sample % len(schemes)
        for scheme in schemes[offset:] + schemes[:offset]:
            start = npu.Event(enable_timing=True)
            end = npu.Event(enable_timing=True)
            npu.synchronize()
            start.record()
            if graphs:
                graphs[scheme].replay()
            else:
                for _ in range(repeats):
                    device_case.call(scheme)
            end.record()
            end.synchronize()
            elapsed = float(start.elapsed_time(end)) * 1000.0 / repeats
            if not np.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError(f"{scheme}: invalid NPU event interval {elapsed}")
            timings[scheme].append(elapsed)
    return {
        scheme: {
            "median_us": statistics.median(values),
            "mean_us": statistics.mean(values),
            "min_us": min(values),
            "event_samples_us": values,
        }
        for scheme, values in timings.items()
    }


def _case_report(case):
    fixture = case.fixture
    eps = float(fixture.eps)
    sx = float(fixture.input_scale)
    rho_fp64 = np.sqrt(WIDTH / (fixture.square_sum.astype(np.float64) + eps * WIDTH / sx**2))
    rho_error = np.abs(case.reciprocal_q16.astype(np.float64) / 65536 - rho_fp64)
    checks = _cpu_checks(case)
    output_delta = _u8_delta(case.fixed_expected_u8, case.expected_u8)
    return {
        "fixture": fixture.path.name,
        "fixture_sha256": hashlib.sha256(fixture.path.read_bytes()).hexdigest(),
        "site": fixture.site,
        "rows": fixture.residual.shape[0],
        "hidden_width": WIDTH,
        "projection_width": case.weight_fp32.shape[0],
        "epsilon": eps,
        "input_scale": sx,
        "input_zero": fixture.input_zero,
        "output_scale": float(case.output_scale),
        "output_zero": case.output_zero,
        "eps_term_q8": case.eps_term_q8,
        "output_multiplier_fractional_bits": MULTIPLIER_FRACTIONAL_BITS,
        "fixedpoint_abs_product_bound": case.fixedpoint_abs_product_bound,
        "cpu_rho_q16_max_abs_error": float(rho_error.max()),
        "cpu_rho_q16_max_rel_error": float((rho_error / rho_fp64).max()),
        "cpu_check_mismatches": checks,
        "cpu_irq_vs_exact_u8": output_delta,
        "cpu_projection_quality": {
            "fp32": compare_projection(case.float_expected_u8, case, expected_u8=case.float_expected_u8),
            "exact": compare_projection(case.expected_u8, case),
            "irq": compare_projection(case.fixed_expected_u8, case, expected_u8=case.fixed_expected_u8),
        },
        "passed": not any(checks.values()),
    }


def _run_case(case, args, device_projection, npu, device):
    report = _case_report(case)
    print(
        f"{report['site']} M{report['rows']} N{report['projection_width']} "
        f"CPU INT checks: {report['cpu_check_mismatches']}; "
        f"IRQ vs exact U8: {report['cpu_irq_vs_exact_u8']}",
        flush=True,
    )
    if args.cpu_check_only:
        return report

    from kernels import projection_tiles

    dims = (report["rows"], report["projection_width"])
    report["cube_tile"] = list(args.cube_tile or projection_tiles(*dims)) if args.dot == "triton" else None
    report["epilogue_block"] = args.epilogue_block or (512 if report["rows"] == 1 else 2048)
    device_case = device_projection(
        case, device=device, dot_backend=args.dot, cube_tile=args.cube_tile,
        fixed_backend=args.fixed, epilogue_block=args.epilogue_block,
    )
    results = {}
    for scheme in SCHEMES:
        device_case.call(scheme)
        results[scheme] = {
            name: np.asarray(value).copy() for name, value in device_case.result(scheme).items()
        }
    report["schemes"] = validate_device(results, case)
    report["device_irq_vs_exact_u8"] = _u8_delta(results["irq"]["u8"], results["exact"]["u8"])
    report["passed"] &= all(metrics["passed"] for metrics in report["schemes"].values())
    report["passed"] &= report["device_irq_vs_exact_u8"]["max_code_delta"] <= FP32_U8_TOLERANCE
    timing = time_device(device_case, npu, args.warmup, args.samples, args.repeats, args.timing)
    for scheme, metrics in report["schemes"].items():
        metrics["timing"] = timing[scheme]
        print(
            f"  {scheme}: {timing[scheme]['median_us']:.3f} μs median, "
            f"U8 mismatches {metrics['u8_mismatches']}, max delta {metrics['max_u8_delta']}, "
            f"dequant MAE {metrics['dequant_mae_vs_fp32']:.6g}, pass={metrics['passed']}",
            flush=True,
        )
    irq_us = timing["irq"]["median_us"]
    report["median_latency_ratio"] = {
        "fp32_over_irq": timing["fp32"]["median_us"] / irq_us,
        "exact_over_irq": timing["exact"]["median_us"] / irq_us,
    }
    if report["rows"] == 64:
        cross = verify_row_replay(device_case, results, case)
        report["same_rows_m64_vs_64_m1"] = cross
        report["passed"] &= all(metrics["passed"] for metrics in cross.values())
        print(f"  M64 vs 64 M1 calls on identical rows: {cross}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True)
    parser.add_argument("--synthetic", action="store_true", help="Use fixed-seed test weights")
    parser.add_argument("--sites", choices=tuple(SITE_OUTPUT_WIDTHS), nargs="+")
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--device", type=int, default=0, help="Ascend device index")
    parser.add_argument("--warmup", type=int, default=8, help="Warm-up pipeline calls per scheme")
    parser.add_argument("--samples", type=int, default=7, help="NPU event intervals per scheme")
    parser.add_argument("--repeats", type=int, default=12, help="Pipeline calls per event interval")
    parser.add_argument("--dot", choices=("triton", "vendor"), default="triton")
    parser.add_argument("--fixed", choices=("split32", "wide"), default="split32")
    parser.add_argument("--cube-tile", nargs=3, type=int, metavar=("M", "N", "K"))
    parser.add_argument("--epilogue-block", type=int, choices=(512, 1024, 2048, 4096))
    parser.add_argument("--timing", choices=("stream", "graph"), default="stream")
    parser.add_argument("--cpu-check-only", action="store_true", help="Prepare and verify CPU references")
    add_projection_weight_arguments(parser, required=False)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.repeats) <= 0:
        parser.error("--warmup, --samples and --repeats must be positive")
    if args.cube_tile:
        bm, bn, bk = args.cube_tile
        if bm not in (16, 32, 64) or bn not in (64, 128, 256) or bk not in (64, 128, 256, 512):
            parser.error("--cube-tile must use supported M, N and K tile sizes")
    if args.synthetic and (args.input_weight or args.post_weight):
        parser.error("Choose either --synthetic or the two projection weight paths")
    if not args.synthetic and (args.input_weight is None or args.post_weight is None):
        parser.error("Supply both --input-weight and --post-weight, or use --synthetic")

    weights = synthetic_weights() if args.synthetic else load_site_weights(args)
    fixtures = load_fixtures(args.fixtures)
    print("Preparing CPU references for full-width Q/Gate projections", flush=True)
    cases = prepare_projection(fixtures, weights)
    metadata = {
        "backend": "CPU reference",
        "weights": weight_metadata(weights, args),
        "output_grid": "one FP32 projection min-max U8 grid per site shared by all schemes and both shapes",
        "synthetic_weights": args.synthetic,
    }
    device_projection = npu = device = None
    if not args.cpu_check_only:
        from importlib.metadata import PackageNotFoundError, version

        import torch
        import torch_npu
        import triton
        from kernels import DeviceProjection

        device_projection = DeviceProjection
        npu = torch.npu
        device = f"npu:{args.device}"
        npu.set_device(device)
        # The floating baseline uses torch.mm. Disable its reduced-precision
        # HF32 mode before any warm-up or validation calls.
        npu.matmul.allow_hf32 = False
        try:
            flagtree_version = version("flagtree")
        except PackageNotFoundError:
            flagtree_version = None
        metadata.update(
            backend="Ascend Triton–TLE",
            device=device,
            device_name=npu.get_device_name(args.device),
            dot_backend=args.dot,
            fixed_backend=args.fixed,
            cube_tile_override=args.cube_tile,
            epilogue_block_override=args.epilogue_block,
            torch_version=str(torch.__version__),
            torch_npu_version=str(torch_npu.__version__),
            triton_version=str(triton.__version__),
            flagtree_version=flagtree_version,
            torch_npu_matmul_allow_hf32=bool(npu.matmul.allow_hf32),
            timing=args.timing,
            timing_scope="NPU events across complete calls, from FP32 residual to projected U8",
            warmup_calls=args.warmup,
            samples=args.samples,
            calls_per_sample=args.repeats,
        )
    report = {"environment": metadata, "schemes": SCHEMES, "cases": []}
    for (site, _), case in cases.items():
        if not args.sites or site in args.sites:
            report["cases"].append(_run_case(case, args, device_projection, npu, device))
    report["passed"] = all(case["passed"] for case in report["cases"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{'PASS' if report['passed'] else 'FAIL'} | {args.output}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
