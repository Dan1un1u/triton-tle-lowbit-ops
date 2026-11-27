"""Run the same W4A8 Linear checks on NVIDIA or Ascend."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from w4a8.reference import pack_weight_codes, relative_l2, torch_w4a8_reference


ERROR_LIMIT = 0.01


def check_case(linear, device, name, activation, weights, scales, activation_scale, zero_point):
    m, k = activation.shape
    n = weights.shape[0]
    print(f"CHECK {name} M={m} N={n} K={k} zero_point={zero_point}", flush=True)
    packed, weight_sums = pack_weight_codes(weights)
    expected = torch_w4a8_reference(activation, weights, scales, activation_scale, zero_point)
    actual = linear(
        activation.to(device), packed.to(device), scales.to(device), weight_sums.to(device),
        activation_scale, zero_point,
    ).cpu()
    error = relative_l2(actual, expected)
    passed = error < ERROR_LIMIT
    result = {
        "case": name, "m": m, "n": n, "k": k, "zero_point": zero_point,
        "relative_l2": error, "max_abs_error": (actual - expected).abs().max().item(),
        "limit": ERROR_LIMIT, "pass": passed,
    }
    print("RESULT " + json.dumps(result), flush=True)
    if not passed:
        raise AssertionError(f"{name}: relative L2 {error:.8g} must be below {ERROR_LIMIT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cuda", "npu"))
    parser.add_argument("--fixture", type=Path, help="optional Llama Down projection fixture")
    args = parser.parse_args()
    if args.device == "npu":
        import torch_npu
        torch_npu.npu.set_device(0)
    else:
        torch.cuda.set_device(0)

    import triton
    from w4a8.linear import w4a8_linear

    torch.set_num_threads(1)
    device = torch.device(f"{args.device}:0")
    print(f"FLAGTREE={version('flagtree')} TRITON={triton.__version__}", flush=True)
    print(f"TARGET={triton.runtime.driver.active.get_current_target()}", flush=True)
    kernel_source = Path(__file__).resolve().parent / "w4a8" / "linear.py"
    print(f"KERNEL_SOURCE_SHA256={hashlib.sha256(kernel_source.read_bytes()).hexdigest()}", flush=True)

    generator = torch.Generator().manual_seed(20261127)
    weight = torch.randint(-8, 8, (45, 79), generator=generator, dtype=torch.int8)
    weight[0, :4] = torch.tensor([-8, -7, 0, 7], dtype=torch.int8)
    scales = torch.rand(45, generator=generator) * 0.02 + 0.001
    activation = torch.randint(0, 256, (37, 79), generator=generator, dtype=torch.int64).to(torch.uint8)
    activation[0, :3] = torch.tensor([0, 128, 255], dtype=torch.uint8)
    check_case(w4a8_linear, device, "odd_shape", activation, weight, scales, 0.0125, 91)
    check_case(w4a8_linear, device, "zero_reference", torch.full_like(activation, 255),
               weight, scales, 0.0125, 255)

    if args.fixture:
        print(f"FIXTURE_SHA256={hashlib.sha256(args.fixture.read_bytes()).hexdigest()}", flush=True)
        with np.load(args.fixture, allow_pickle=False) as fixture:
            activation = torch.from_numpy(fixture["activation_u8"])
            weight = torch.from_numpy(fixture["weight_i4_codes"])
            scales = torch.from_numpy(fixture["weight_scales"])
            activation_scale = float(fixture["activation_scale"].item())
            zero_point = int(fixture["activation_zero_point"].item())
            print(f"MODEL_PACKAGE={fixture['model_package'].item()} "
                  f"ACTIVATIONS={fixture['activation_source'].item()}", flush=True)
        for rows in sorted({1, activation.shape[0]}):
            check_case(w4a8_linear, device, "llama3_down", activation[:rows], weight, scales,
                       activation_scale, zero_point)


if __name__ == "__main__":
    main()
