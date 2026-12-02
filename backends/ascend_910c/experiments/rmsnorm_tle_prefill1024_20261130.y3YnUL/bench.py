"""Validate and time the RMSNorm A/B/C implementations on an Ascend NPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


SCHEMES = {
    "A": {"description": "U8 quantization, integer square sum, finish", "launches": 3},
    "B": {"description": "Fused U8 quantization and integer square sum, finish", "launches": 2},
    "C": {"description": "FP32 RMSNorm and U8 output quantization", "launches": 1},
}
PREFILL_FIXTURE_ROWS = 64
FIXTURE_NAMES = {
    (site, rows): f"layer0_{site}_rmsnorm_{phase}_m{rows}_cpu.npz"
    for site in ("input", "post_attention")
    for phase, rows in (("decode", 1), ("prefill", PREFILL_FIXTURE_ROWS))
}


def find_fixtures(paths, prefill_only=False):
    candidates = {}
    names = {key: name for key, name in FIXTURE_NAMES.items() if not prefill_only or key[1] > 1}
    expected = set(names.values())
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        files = path.rglob("layer0_*_rmsnorm_*_cpu.npz") if path.is_dir() else (path,)
        for candidate in files:
            if candidate.name not in expected or not candidate.is_file():
                continue
            candidate = candidate.resolve()
            previous = candidates.setdefault(candidate.name, candidate)
            if previous != candidate and previous.read_bytes() != candidate.read_bytes():
                raise ValueError(f"Conflicting copies of {candidate.name}: {previous} and {candidate}")
    missing = expected - candidates.keys()
    if missing:
        raise FileNotFoundError("Missing CPU fixtures: " + ", ".join(sorted(missing)))
    return {key: candidates[name] for key, name in names.items()}


def load_fixture(path, site, rows):
    with np.load(path, allow_pickle=False) as data:
        sample = {key: data[key] for key in data.files if key.startswith("rms_")}
    expected = {
        "rms_residual": ((rows, 3072), np.float32),
        "rms_gamma": ((3072,), np.float16),
        "rms_shadow": ((rows, 3072), np.uint8),
        "rms_square_sum": ((rows,), np.int32),
        "rms_output": ((rows, 3072), np.uint8),
        "rms_output_unquantized_f32": ((rows, 3072), np.float32),
    }
    if sample["rms_site"].item() != site:
        raise ValueError(f"{path.name} does not contain the expected {site} RMSNorm")
    for name, (shape, dtype) in expected.items():
        if sample[name].shape != shape or sample[name].dtype != dtype:
            raise ValueError(f"{path.name}: {name} must have shape {shape} and dtype {dtype}")
    sample["path"] = path
    return sample


def quantize_u8(x, scale, zero):
    encoded = x * (np.float32(1) / scale) + np.float32(zero)
    return np.trunc(np.clip(encoded, 0, 255) + np.float32(0.5)).astype(np.uint8)


def host_reference(sample):
    x = sample["rms_residual"]
    gamma = sample["rms_gamma"].astype(np.float32)
    sx = np.float32(sample["rms_input_scale"].item())
    zx = int(sample["rms_input_zero"].item())
    sy = np.float32(sample["rms_output_scale"].item())
    zy = int(sample["rms_output_zero"].item())
    eps = np.float32(sample["rms_epsilon"].item())
    shadow = quantize_u8(x, sx, zx)
    q = shadow.astype(np.int32) - zx
    square_sum = np.sum(q * q, axis=1, dtype=np.int32)
    real_sum = (square_sum.astype(np.float32) * sx) * sx
    inverse = np.float32(1) / np.sqrt(real_sum / np.float32(x.shape[1]) + eps)
    coefficient = (sx * inverse) / sy
    encoded = (q.astype(np.float32) * gamma) * coefficient[:, None] + np.float32(zy)
    output = np.clip(np.trunc(encoded + np.float32(0.5)), 0, 255).astype(np.uint8)
    mean_square = np.mean(x * x, axis=1, keepdims=True, dtype=np.float32)
    floating = (x * (np.float32(1) / np.sqrt(mean_square + eps))) * gamma
    floating_affine = (floating / sy) + np.float32(zy)
    floating_output_u8 = np.trunc(
        np.clip(floating_affine, 0, 255) + np.float32(0.5)
    ).astype(np.uint8)
    return {
        "shadow": shadow,
        "q": q,
        "square_sum": square_sum,
        "output": output,
        "floating_output": floating,
        "floating_output_u8": floating_output_u8,
    }


def count_mismatches(actual, expected):
    return int(np.count_nonzero(actual != expected))


def maximum_code_delta(actual, expected):
    return int(np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16))))


def dequant_error(output, sample, floating_reference):
    scale = np.float32(sample["rms_output_scale"].item())
    zero = int(sample["rms_output_zero"].item())
    dequantized = (output.astype(np.float32) - zero) * scale
    error = np.abs(dequantized - floating_reference)
    return {"mean_abs": float(np.mean(error, dtype=np.float64)), "max_abs": float(np.max(error))}


class DeviceCase:
    def __init__(self, sample, torch, device, launch, enable_fp_fusion, precise_math):
        self.launch = launch
        self.enable_fp_fusion = enable_fp_fusion
        self.precise_math = precise_math
        self.scalars = (
            float(sample["rms_input_scale"].item()),
            int(sample["rms_input_zero"].item()),
            float(sample["rms_output_scale"].item()),
            int(sample["rms_output_zero"].item()),
            float(sample["rms_epsilon"].item()),
        )
        self.x = torch.from_numpy(sample["rms_residual"]).to(device)
        self.gamma = torch.from_numpy(sample["rms_gamma"]).to(device)
        self.buffers = {}
        self.row_views = {}
        rows, width = self.x.shape
        for scheme in SCHEMES:
            output = torch.empty((rows, width), device=device, dtype=torch.uint8)
            if scheme == "C":
                shadow, square_sum = None, None
            else:
                shadow = torch.empty_like(output)
                square_sum = torch.empty((rows,), device=device, dtype=torch.int32)
            self.buffers[scheme] = (shadow, square_sum, output)
            if rows > 1:
                self.row_views[scheme] = tuple(
                    (
                        self.x[i : i + 1],
                        shadow[i : i + 1] if shadow is not None else None,
                        square_sum[i : i + 1] if square_sum is not None else None,
                        output[i : i + 1],
                    )
                    for i in range(rows)
                )

    def _launch(self, scheme, x, shadow, square_sum, output):
        self.launch(
            x, self.gamma, *self.scalars, scheme, shadow=shadow, square_sum=square_sum,
            output=output, enable_fp_fusion=self.enable_fp_fusion, precise_math=self.precise_math,
        )

    def call(self, scheme):
        self._launch(scheme, self.x, *self.buffers[scheme])

    def call_rows(self, scheme):
        for row in self.row_views[scheme]:
            self._launch(scheme, *row)

    def result(self, scheme):
        shadow, square_sum, output = self.buffers[scheme]
        result = {"output": output.cpu().numpy().copy()}
        if shadow is not None:
            result["shadow"] = shadow.cpu().numpy().copy()
            result["q"] = result["shadow"].astype(np.int32) - self.scalars[1]
            result["square_sum"] = square_sum.cpu().numpy().copy()
        return result


def time_calls(npu, calls, warmup, repeats, iterations):
    schemes = tuple(calls)
    for call in calls.values():
        for _ in range(warmup):
            call()
        npu.synchronize()

    samples = {scheme: [] for scheme in schemes}
    for repeat in range(repeats):
        first = repeat % len(schemes)
        for scheme in schemes[first:] + schemes[:first]:
            start = npu.Event(enable_timing=True)
            end = npu.Event(enable_timing=True)
            call = calls[scheme]
            start.record()
            for _ in range(iterations):
                call()
            end.record()
            end.synchronize()
            elapsed_us = float(start.elapsed_time(end)) * 1000.0 / iterations
            if elapsed_us <= 0:
                raise RuntimeError(f"{scheme}: NPU event timing returned a nonpositive interval")
            samples[scheme].append(elapsed_us)
    return {
        scheme: {
            "mean_us": statistics.mean(times),
            "median_us": statistics.median(times),
            "min_us": min(times),
            "samples_us": times,
            "calls_per_sample": iterations,
            "warmup_calls": warmup,
        }
        for scheme, times in samples.items()
    }


def median_ratios(timings):
    median_b = timings["B"]["median_us"]
    return {
        "A_over_B": timings["A"]["median_us"] / median_b,
        "C_over_B": timings["C"]["median_us"] / median_b,
    }


def run_case(site, rows, sample, host, args, torch, device, launch):
    fixture = {
        "shadow": sample["rms_shadow"],
        "q": sample["rms_shadow"].astype(np.int32) - int(sample["rms_input_zero"].item()),
        "square_sum": sample["rms_square_sum"],
        "output": sample["rms_output"],
    }
    host_mismatches = {key: count_mismatches(host[key], expected) for key, expected in fixture.items()}
    print(f"\n{site} / M{rows} / {sample['path'].name}", flush=True)
    print(f"  CPU fixture recomputation mismatches: {host_mismatches}", flush=True)
    entry = {
        "site": site,
        "rows": rows,
        "width": sample["rms_residual"].shape[1],
        "fixture": sample["path"].name,
        "fixture_sha256": hashlib.sha256(sample["path"].read_bytes()).hexdigest(),
        "host_fixture_mismatches": host_mismatches,
        "fixture_fp32_reference_max_abs": float(
            np.max(np.abs(host["floating_output"] - sample["rms_output_unquantized_f32"]))
        ),
        "quantization": {
            name: sample[f"rms_{name}"].item()
            for name in ("input_scale", "input_zero", "output_scale", "output_zero", "epsilon")
        },
        "schemes": {},
    }
    if "fixture_repeats" in sample:
        entry["fixture_rows"] = PREFILL_FIXTURE_ROWS
        entry["fixture_repeats"] = sample["fixture_repeats"]
    valid = not any(host_mismatches.values())
    if args.cpu_check_only:
        return entry, valid

    case = DeviceCase(sample, torch, device, launch, args.enable_fp_fusion, args.precise_math)
    results = {}
    for scheme in SCHEMES:
        case.call(scheme)
        results[scheme] = case.result(scheme)
        actual = results[scheme]
        accuracy = dequant_error(actual["output"], sample, host["floating_output"])
        if scheme == "C":
            mismatches = {
                "u8_vs_cpu_fp32_path": count_mismatches(actual["output"], host["floating_output_u8"])
            }
            code_delta = maximum_code_delta(actual["output"], host["floating_output_u8"])
            valid &= code_delta <= 1
        else:
            mismatches = {
                key: count_mismatches(actual[key], expected) for key, expected in fixture.items()
            }
            code_delta = maximum_code_delta(actual["output"], fixture["output"])
            valid &= not any(mismatches.values())
        entry["schemes"][scheme] = {
            "mismatches": mismatches,
            "max_output_code_delta": code_delta,
            "dequant_error_vs_fp32": accuracy,
        }

    timed_calls = {scheme: lambda scheme=scheme: case.call(scheme) for scheme in SCHEMES}
    timings = time_calls(torch.npu, timed_calls, args.warmup, args.repeats, args.iterations)
    for scheme, metrics in entry["schemes"].items():
        timing = timings[scheme]
        metrics["timing"] = timing
        accuracy = metrics["dequant_error_vs_fp32"]
        print(
            f"  {scheme}: median {timing['median_us']:.3f} us, "
            f"mean {timing['mean_us']:.3f} us, "
            f"dequant MAE {accuracy['mean_abs']:.7g}, max {accuracy['max_abs']:.7g}, "
            f"code delta {metrics['max_output_code_delta']}, mismatches {metrics['mismatches']}",
            flush=True,
        )
    ratios = median_ratios(timings)
    entry["median_latency_ratios"] = ratios
    print(f"  Median latency ratios A/B {ratios['A_over_B']:.3f}×, C/B {ratios['C_over_B']:.3f}×", flush=True)

    ab = {key: count_mismatches(results["A"][key], results["B"][key]) for key in fixture}
    valid &= not any(ab.values())
    entry["a_vs_b_mismatches"] = ab
    print(f"  A vs B bitwise mismatches: {ab}", flush=True)
    if rows > 1:
        serial_results = {}
        entry[f"same_rows_as_{rows}_decode_calls"] = serial_results
        for scheme in SCHEMES:
            case.call_rows(scheme)
            serial = case.result(scheme)
            mismatches = {
                key: count_mismatches(actual, results[scheme][key]) for key, actual in serial.items()
            }
            code_delta = maximum_code_delta(serial["output"], results[scheme]["output"])
            valid &= not any(mismatches.values())
            serial_results[scheme] = {
                f"mismatches_vs_m{rows}": mismatches,
                "max_output_code_delta": code_delta,
            }
            if rows != PREFILL_FIXTURE_ROWS:
                print(f"  {scheme} M{rows} vs {rows} x M1: mismatches {mismatches}", flush=True)
    if rows == PREFILL_FIXTURE_ROWS:
        row_calls = {scheme: lambda scheme=scheme: case.call_rows(scheme) for scheme in SCHEMES}
        row_timings = time_calls(
            torch.npu, row_calls, max(1, args.warmup // rows), args.repeats,
            max(1, args.iterations // rows),
        )
        for scheme, metrics in serial_results.items():
            timing = row_timings[scheme]
            metrics["timing_total_64_rows"] = timing
            print(
                f"  {scheme} M64 vs 64 x M1: mismatches {metrics['mismatches_vs_m64']}, "
                f"total serial median {timing['median_us']:.3f} us",
                flush=True,
            )
        row_ratios = median_ratios(row_timings)
        entry["same_rows_as_64_decode_calls_median_latency_ratios"] = row_ratios
        print(
            f"  Serial M1 median latency ratios A/B {row_ratios['A_over_B']:.3f}×, "
            f"C/B {row_ratios['C_over_B']:.3f}×",
            flush=True,
        )
    return entry, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True, help="NPZ files or directories")
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--device", type=int, default=0, help="NPU index")
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up calls per scheme and case")
    parser.add_argument("--repeats", type=int, default=7, help="Independent NPU event pairs per case")
    parser.add_argument("--iterations", type=int, default=40, help="Calls per timed NPU event pair")
    parser.add_argument(
        "--prefill-rows", type=int, default=PREFILL_FIXTURE_ROWS,
        help="Rows per prefill call, obtained by repeating the 64-row fixture in order",
    )
    parser.add_argument("--prefill-only", action="store_true", help="Skip the standalone decode fixtures")
    parser.add_argument("--enable-fp-fusion", action="store_true")
    parser.add_argument(
        "--precise-math", action="store_true",
        help="Opt in to explicit rounded divide and square root on backends that support them",
    )
    parser.add_argument("--cpu-check-only", action="store_true")
    args = parser.parse_args()
    if min(args.warmup, args.repeats, args.iterations) < 1:
        parser.error("--warmup, --repeats and --iterations must be positive")
    if args.prefill_rows < PREFILL_FIXTURE_ROWS or args.prefill_rows % PREFILL_FIXTURE_ROWS:
        parser.error("--prefill-rows must be a positive multiple of 64")

    paths = find_fixtures(args.fixtures, args.prefill_only)
    torch, device, launch = None, None, None
    metadata = {"backend": "CPU reference check"}
    if not args.cpu_check_only:
        from importlib.metadata import version
        import torch
        import torch_npu
        import triton
        from kernels import launch

        device = f"npu:{args.device}"
        torch.npu.set_device(device)
        metadata = {
            "backend": "Ascend Triton—TLE",
            "tle_residual_staging": "tle.dsa.copy stages FP32 residual rows in Ascend UB",
            "device": device,
            "device_name": torch.npu.get_device_name(args.device),
            "torch_version": str(torch.__version__),
            "torch_npu_version": str(torch_npu.__version__),
            "triton_version": str(triton.__version__),
            "flagtree_version": version("flagtree"),
            "enable_fp_fusion": args.enable_fp_fusion,
            "precise_math": args.precise_math,
            "timing": "NPU event milliseconds converted to microseconds per full A/B/C call",
            "timing_scheme_order": ["A/B/C", "B/C/A", "C/A/B"],
            "warmup_calls": args.warmup,
            "timed_calls_per_sample": args.iterations,
            "timed_samples": args.repeats,
        }
    report = {"environment": metadata, "schemes": SCHEMES, "cases": []}
    passed = True
    for (site, rows), path in paths.items():
        sample = load_fixture(path, site, rows)
        if rows == PREFILL_FIXTURE_ROWS and args.prefill_rows > rows:
            repeats = args.prefill_rows // rows
            for key in ("residual", "shadow", "square_sum", "output", "output_unquantized_f32"):
                values = sample[f"rms_{key}"]
                sample[f"rms_{key}"] = np.concatenate([values] * repeats, axis=0)
            sample["fixture_repeats"] = repeats
            rows = args.prefill_rows
        entry, case_passed = run_case(site, rows, sample, host_reference(sample), args, torch, device, launch)
        report["cases"].append(entry)
        passed &= case_passed
    report["passed"] = passed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n{'PASS' if passed else 'FAIL'} | {args.output}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
