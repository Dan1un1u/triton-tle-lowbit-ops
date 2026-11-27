"""Compare W4A8 Down with vendor FP16 Linear on a single device."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from w4a8.reference import pack_weight_codes, relative_l2, torch_w4a8_reference


def timings(fn, accelerator, warmup, repeats):
    for _ in range(warmup):
        fn()
    accelerator.synchronize()
    starts = [accelerator.Event(enable_timing=True) for _ in range(repeats)]
    ends = [accelerator.Event(enable_timing=True) for _ in range(repeats)]
    for start, end in zip(starts, ends, strict=True):
        start.record()
        fn()
        end.record()
    accelerator.synchronize()
    return [start.elapsed_time(end) * 1000.0 for start, end in zip(starts, ends, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cuda", "npu"))
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")

    if args.device == "npu":
        import torch_npu
        accelerator = torch_npu.npu
        vendor_linear = torch_npu.npu_linear
        vendor_name = "CANN via torch_npu.npu_linear"
    else:
        accelerator = torch.cuda
        torch.backends.cuda.preferred_blas_library("cublas")
        vendor_linear = torch.nn.functional.linear
        vendor_name = "cuBLAS via torch.nn.functional.linear"

    from w4a8.linear import w4a8_linear

    accelerator.set_device(0)
    device = torch.device(f"{args.device}:0")
    torch.set_num_threads(1)
    with np.load(args.fixture, allow_pickle=False) as fixture:
        all_a = torch.from_numpy(fixture["activation_u8"])
        codes = torch.from_numpy(fixture["weight_i4_codes"])
        scales = torch.from_numpy(fixture["weight_scales"])
        a_scale = float(fixture["activation_scale"].item())
        zero_point = int(fixture["activation_zero_point"].item())
        model_package = str(fixture["model_package"].item())
        activation_source = str(fixture["activation_source"].item())
    if all_a.shape[0] < 64:
        raise ValueError("benchmark needs at least 64 activation rows")

    weights, sums = pack_weight_codes(codes)
    packed = weights.to(device)
    device_scales = scales.to(device)
    device_sums = sums.to(device)
    fp16_w = (codes.float() * scales[:, None]).to(device, torch.float16)
    for rows in (1, 64):
        a = all_a[:rows].contiguous()
        q_a = a.to(device)
        fp16_a = ((a.float() - zero_point) * a_scale).to(device, torch.float16)

        def lowbit():
            return w4a8_linear(
                q_a, packed, device_scales, device_sums, a_scale, zero_point,
                output_dtype=torch.float16,
            )

        def vendor():
            return vendor_linear(fp16_a, fp16_w)

        expected = torch_w4a8_reference(a, codes, scales, a_scale, zero_point).half()
        error = relative_l2(lowbit().cpu(), expected)
        if not error < 0.01:
            raise AssertionError(f"FP16 output does not match the W4A8 reference: {error:.8g}")
        vendor_output = vendor()
        if vendor_output.shape != expected.shape or vendor_output.dtype != torch.float16:
            raise RuntimeError("vendor result must have matching shape and FP16 dtype")

        # Alternate order and report the median of both passes.
        vendor_times = timings(vendor, accelerator, args.warmup, args.repeats)
        lowbit_times = timings(lowbit, accelerator, args.warmup, args.repeats)
        lowbit_times += timings(lowbit, accelerator, args.warmup, args.repeats)
        vendor_times += timings(vendor, accelerator, args.warmup, args.repeats)
        vendor_us = statistics.median(vendor_times)
        w4a8_us = statistics.median(lowbit_times)
        print("OP_BENCH " + json.dumps({
            "device": args.device,
            "vendor": vendor_name,
            "model_package": model_package,
            "activation_source": activation_source,
            "m": rows, "n": codes.shape[0], "k": a.shape[1],
            "fp16_us": vendor_us, "w4a8_us": w4a8_us,
            "speedup": vendor_us / w4a8_us, "relative_l2": error,
            "samples_per_arm": len(vendor_times),
        }), flush=True)


if __name__ == "__main__":
    main()
