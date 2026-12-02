"""Time the shared quantized RMSNorm and SwiGLU against CoreX fused ops."""

import json
from statistics import median

import torch
from sgl_kernel import fused_add_rmsnorm, silu_and_mul

from portable.rmsnorm import qwen3_rmsnorm_quant
from portable.swiglu import swiglu_int8
from quant_attention.reference import relative_l2
from qwen3_int8.bench_gemm import latency_samples


WARMUP = 10
REPEATS = 40


def _measure(name, rows, width, reference, vendor, lowbit):
    codes, scales, *_ = lowbit()
    expected_scale = reference.abs().amax(1, keepdim=True) / 127
    divisor = torch.where(expected_scale > 0, expected_scale, 1.0)
    expected_codes = (reference / divisor).round().clamp(-127, 127)
    expected = expected_codes * expected_scale
    error = relative_l2(codes.cpu().float() * scales.cpu().reshape(-1, 1), expected)
    if not error < 0.01:
        raise AssertionError(f"{name} same-precision relative L2 is {error:.7g}")
    float_us = median(latency_samples(vendor, torch.cuda, WARMUP, REPEATS))
    int8_us = median(latency_samples(lowbit, torch.cuda, WARMUP, REPEATS))
    print(json.dumps({
        "op": name, "rows": rows, "width": width, "samples_per_arm": REPEATS,
        "vendor_float_us": float_us, "int8_us": int8_us,
        "speedup": float_us / int8_us, "relative_l2": error,
    }), flush=True)


def _rmsnorm(rows, generator):
    width = 2048
    x = torch.randn((rows, width), generator=generator).bfloat16()
    residual = torch.randn(x.shape, generator=generator).bfloat16()
    gamma = torch.randn(width, generator=generator).bfloat16()
    total = x.float() + residual.float()
    unit = (total * torch.rsqrt(total.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
    reference = (unit.float() * gamma.float()).bfloat16().float()
    x, residual, gamma = [tensor.cuda() for tensor in (x, residual, gamma)]
    ready_inputs = iter([(x.clone(), residual.clone()) for _ in range(WARMUP + REPEATS)])
    out = (torch.empty_like(x, dtype=torch.int8), torch.empty(rows, device=x.device), torch.empty_like(x))

    def vendor():
        ready_x, ready_residual = next(ready_inputs)
        fused_add_rmsnorm(ready_x, ready_residual, gamma, eps=1e-6)

    def lowbit():
        return qwen3_rmsnorm_quant(x, residual, gamma, out=out)

    torch.testing.assert_close(lowbit()[2].cpu(), total.bfloat16(), rtol=0, atol=0)
    _measure("BF16 residual RMSNorm", rows, width, reference, vendor, lowbit)


def _swiglu(rows, generator):
    width = 384
    packed = torch.randn((rows, 2 * width), generator=generator).half()
    gate, up = packed.float().chunk(2, dim=1)
    reference = (torch.nn.functional.silu(gate) * up).half().float()
    packed = packed.cuda()
    output = torch.empty((rows, width), dtype=packed.dtype, device=packed.device)
    out = (torch.empty_like(output, dtype=torch.int8), torch.empty(rows, device=packed.device))

    def vendor():
        silu_and_mul(packed, out=output)

    def lowbit():
        return swiglu_int8(packed, out=out)

    _measure("FP16 SwiGLU", rows, width, reference, vendor, lowbit)


if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(20261203)
    for m in (1, 2048):
        _rmsnorm(m, rng)
        _swiglu(m, rng)
