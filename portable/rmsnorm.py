"""Qwen3-30B prefill residual RMSNorm and symmetric per-token INT8 quantization."""

import torch
import triton
import triton.language as tl


@triton.jit
def _residual_rmsnorm_int8(X, Residual, Gamma, Codes, Scale, NextResidual, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    index = row * WIDTH + col
    total = tl.load(X + index).to(tl.float32) + tl.load(Residual + index).to(tl.float32)
    tl.store(NextResidual + index, total.to(tl.bfloat16))
    rho = tl.rsqrt(tl.sum(total * total, axis=0) * (1.0 / WIDTH) + 1.0e-6)
    # The prefill path rounds the unit vector and the weighted output to BF16.
    unit = (total * rho).to(tl.bfloat16).to(tl.float32)
    gamma = tl.load(Gamma + col).to(tl.float32)
    normalized = (unit * gamma).to(tl.bfloat16).to(tl.float32)
    maximum = tl.max(tl.abs(normalized), axis=0)
    ratio = normalized * (127.0 / tl.where(maximum > 0.0, maximum, 1.0))
    ratio = tl.maximum(-127.0, tl.minimum(127.0, ratio))
    # The offset addition rounds the bounded FP32 ratio to the nearest even integer.
    code = (ratio + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000
    tl.store(Codes + index, code.to(tl.int8))
    tl.store(Scale + row, maximum * (1.0 / 127.0))


def qwen3_rmsnorm_quant(x, residual, gamma, *, out=None):
    """Return INT8 codes, FP32 token scales and the updated BF16 residual."""
    if x.ndim != 2 or x.shape[1] != 2048 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("x must be contiguous BF16 [M,2048]")
    rows, width = x.shape
    for tensor, shape in ((residual, x.shape), (gamma, (width,))):
        if (tensor.shape != shape or tensor.dtype != x.dtype or tensor.device != x.device
                or not tensor.is_contiguous()):
            raise ValueError("residual and gamma must match the Qwen3 BF16 layout and device")

    spec = ((x.shape, torch.int8), ((rows,), torch.float32), (x.shape, x.dtype))
    if out is None:
        out = tuple(torch.empty(shape, dtype=dtype, device=x.device) for shape, dtype in spec)
    elif len(out) != len(spec) or any(
        tensor.shape != shape or tensor.dtype != dtype or tensor.device != x.device or not tensor.is_contiguous()
        for tensor, (shape, dtype) in zip(out, spec)
    ):
        raise ValueError("out must be contiguous INT8 [M,2048], FP32 [M] and BF16 [M,2048] on the input device")
    if rows:
        _residual_rmsnorm_int8[(rows,)](x, residual, gamma, *out, width, num_warps=4, enable_fp_fusion=False)
    return out
