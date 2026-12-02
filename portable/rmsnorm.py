"""Qwen3-30B prefill residual RMSNorm and symmetric per-token INT8 quantization."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm(X, Residual, Gamma, Codes, Scale, NextResidual, Normalized,
             WIDTH: tl.constexpr, EPS: tl.constexpr, ADD_RESIDUAL: tl.constexpr,
             QUANTIZE: tl.constexpr, OUTPUT_NORMALIZED: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    index = row * WIDTH + col
    total = tl.load(X + index).to(tl.float32)
    if ADD_RESIDUAL:
        total = total + tl.load(Residual + index).to(tl.float32)
        tl.store(NextResidual + index, total.to(tl.bfloat16))
    rho = tl.rsqrt(tl.sum(total * total, axis=0) * (1.0 / WIDTH) + EPS)
    # Round the unit vector and the weighted output to BF16.
    unit = (total * rho).to(tl.bfloat16).to(tl.float32)
    gamma = tl.load(Gamma + col).to(tl.float32)
    normalized = (unit * gamma).to(tl.bfloat16).to(tl.float32)
    if OUTPUT_NORMALIZED:
        tl.store(Normalized + index, normalized)
    if QUANTIZE:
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
        _rmsnorm[(rows,)](x, residual, gamma, *out, None, width, 1e-6, True, True, False,
                          num_warps=4, enable_fp_fusion=False)
    return out


def rmsnorm_bf16(x, gamma, eps, *, residual=None, quantize=False):
    """Return BF16 normalized data, residual and optional per-row INT8 data."""
    width = x.shape[-1]
    if x.dtype != torch.bfloat16 or width not in (128, 2048) or gamma.shape != (width,) or gamma.dtype != x.dtype:
        raise ValueError("RMSNorm expects BF16 inputs with a Qwen3 head or hidden width")
    if residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype):
        raise ValueError("the RMSNorm residual must have the same shape and dtype")
    rows = x.numel() // width
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    next_residual = torch.empty_like(out) if residual is not None else None
    codes = torch.empty((rows, width), device=x.device, dtype=torch.int8) if quantize else None
    scales = torch.empty(rows, device=x.device, dtype=torch.float32) if quantize else None
    if rows:
        _rmsnorm[(rows,)](x.contiguous(), residual.contiguous() if residual is not None else None,
                          gamma.contiguous(), codes, scales, next_residual, out,
                          width, eps, residual is not None, quantize, True, num_warps=4, enable_fp_fusion=False)
    return out, next_residual, (codes, scales) if quantize else None
