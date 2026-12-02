"""Check the shared kernels against matching PyTorch computations on CPU."""

import argparse

import torch

from w4a8.reference import relative_l2

from .rmsnorm import rmsnorm_u8
from .swiglu import swiglu_int8


def check_rmsnorm(device, rng):
    x = torch.randn((3, 3072), generator=rng)
    x[0].zero_()
    x[1, :4] = torch.tensor([-20.0, 20.0, 0.015625, -0.015625])
    gamma = torch.randn(3072, generator=rng, dtype=torch.float16)
    sx, zx, sy, zy, eps = 0.03125, 137, 0.015625, 116, 1.0e-6
    shadow = ((x * (1 / sx) + zx).clamp(0, 255) + 0.5).to(torch.int32)
    centered = shadow - zx
    square_sum = (centered * centered).sum(dim=1, dtype=torch.int32).float()
    real_sum = (square_sum * sx) * sx
    rho = 1.0 / (real_sum / x.shape[1] + eps).sqrt()
    affine = centered.float() * gamma.float() * (sx * rho / sy)[:, None] + zy
    expected = (affine.clamp(0, 255) + 0.5).to(torch.uint8)
    actual = rmsnorm_u8(x.to(device), gamma.to(device), sx, zx, sy, zy, eps).cpu()
    error = relative_l2((actual.float() - zy) * sy, (expected.float() - zy) * sy)
    assert error < 0.01 and (actual[0] == zy).all(), error
    print(f"RMSNorm U8 [3,3072] relative_L2={error:.8g} exact_codes={(actual == expected).sum().item()}/{actual.numel()}")


def check_swiglu(device, rng):
    x = torch.randn((5, 768), generator=rng).half()
    x[0].zero_()
    gate, up = x.float().chunk(2, dim=-1)
    activation = (torch.nn.functional.silu(gate) * up).half().float()
    scale = activation.abs().amax(dim=1) / 127.0
    expected = (activation / torch.where(scale > 0, scale, 1.0)[:, None]).round().clamp(-127, 127).to(torch.int8)
    codes, actual_scale = (tensor.cpu() for tensor in swiglu_int8(x.to(device)))
    error = relative_l2(codes.float() * actual_scale[:, None], expected.float() * scale[:, None])
    scale_error = relative_l2(actual_scale, scale)
    assert error < 0.01 and scale_error < 0.01 and torch.isfinite(actual_scale).all(), (error, scale_error)
    assert not codes[0].any() and actual_scale[0] == 0
    print(f"SwiGLU INT8 [5,768] relative_L2={error:.8g} scale_relative_L2={scale_error:.8g} "
          f"exact_codes={(codes == expected).sum().item()}/{codes.numel()}")


def check_w8a8(device):
    from qwen3_int8.int8_gemm import scaled_int8_gemm

    rng = torch.Generator(device="cpu").manual_seed(20261202)
    a = torch.randint(-127, 128, (17, 128), generator=rng, dtype=torch.int8)
    w = torch.randint(-127, 128, (64, 128), generator=rng, dtype=torch.int8)
    sa = torch.rand(17, generator=rng) / 127 + 0.001
    sw = torch.rand(64, generator=rng) / 127 + 0.001
    accumulator = (a.double() @ w.double().T).float()
    expected = (accumulator * sa[:, None] * sw[None, :]).half()
    actual = scaled_int8_gemm(a.to(device), w.to(device), sa.to(device), sw.to(device)).cpu()
    error = relative_l2(actual, expected)
    assert error < 0.01, error
    print(f"W8A8 [17,64,128] relative_L2={error:.8g}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    if args.device.split(":")[0] == "npu":
        import torch_npu  # Registers the NPU device with PyTorch.

    device = torch.device(args.device)
    rng = torch.Generator(device="cpu").manual_seed(20261202)
    check_rmsnorm(device, rng)
    check_swiglu(device, rng)
    check_w8a8(device)


if __name__ == "__main__":
    main()
