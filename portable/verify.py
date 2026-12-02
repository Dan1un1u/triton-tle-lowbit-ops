"""Check the shared Qwen3-30B W8A8 kernels against matching PyTorch on CPU."""

import argparse

import torch

from quant_attention.reference import relative_l2

from .rmsnorm import qwen3_rmsnorm_quant
from .swiglu import swiglu_int8


def check_rmsnorm(device, rng):
    x = torch.randn((5, 2048), generator=rng).bfloat16()
    residual = torch.randn(x.shape, generator=rng).bfloat16()
    residual[0] = -x[0]
    gamma = torch.randn(2048, generator=rng).bfloat16()
    total = x.float() + residual.float()
    unit = (total * torch.rsqrt(total.square().mean(-1, keepdim=True) + 1.0e-6)).bfloat16()
    normalized = (unit.float() * gamma.float()).bfloat16().float()
    scale = normalized.abs().amax(-1) / 127.0
    divisor = torch.where(scale > 0, scale, 1.0)
    expected = (normalized / divisor[:, None]).round().clamp(-127, 127).to(torch.int8)
    actual, actual_scale, next_residual = (
        tensor.cpu() for tensor in qwen3_rmsnorm_quant(x.to(device), residual.to(device), gamma.to(device))
    )
    error = relative_l2(actual.float() * actual_scale[:, None], expected.float() * scale[:, None])
    scale_error = relative_l2(actual_scale, scale)
    assert error < 0.01 and scale_error < 0.01 and torch.equal(next_residual, total.bfloat16())
    assert not actual[0].any() and actual_scale[0] == 0
    print(f"Qwen3 QKV input RMSNorm [5,2048] relative_L2={error:.8g} scale_relative_L2={scale_error:.8g} "
          f"residual_exact=True exact_codes={(actual == expected).sum().item()}/{actual.numel()}")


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


def check_w8a8(device, rng):
    from qwen3_int8.int8_gemm import scaled_int8_gemm

    # One expert's Down projection at TP=2 has local K=768/2 and output N=2048.
    n, k = 2048, 384
    w = torch.randint(-127, 128, (n, k), generator=rng, dtype=torch.int8)
    sw = (torch.rand(n, generator=rng) / 127 + 0.001).bfloat16()
    device_w, device_sw = w.to(device), sw.to(device)
    for rows in (1, 8):
        a = torch.randint(-127, 128, (rows, k), generator=rng, dtype=torch.int8)
        sa = torch.rand(rows, generator=rng) / 127 + 0.001
        accumulator = (a.double() @ w.double().T).float()
        expected = (accumulator * sa[:, None] * sw.float()[None, :]).bfloat16()
        actual = scaled_int8_gemm(a.to(device), device_w, sa.to(device), device_sw,
                                  output_dtype=torch.bfloat16).cpu()
        error = relative_l2(actual, expected)
        assert error < 0.01, error
        print(f"Qwen3 W8A8 expert Down [M={rows},N={n},K={k}] relative_L2={error:.8g}")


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
    check_w8a8(device, rng)


if __name__ == "__main__":
    main()
