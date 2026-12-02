"""Shared kernel for the affine U8 RMSNorm contract from the 910C scheme B."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _round_u8(value):
    clamped = tl.minimum(tl.maximum(value, 0.0), 255.0)
    return (clamped + 0.5).to(tl.int32)


@triton.jit
def _rmsnorm_u8(X, Gamma, Output, sx, zx, sy, zy, eps,
                WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    index = tl.program_id(0) * WIDTH + col
    residual = tl.load(X + index, valid, other=0.0)
    gamma = tl.load(Gamma + col, valid, other=0.0).to(tl.float32)
    centered = tl.where(valid, _round_u8(residual * (1.0 / sx) + zx) - zx, 0)
    square_sum = tl.sum(centered * centered, axis=0).to(tl.float32)
    real_sum = (square_sum * sx) * sx
    rho = 1.0 / tl.sqrt(real_sum / WIDTH + eps)
    affine = (centered.to(tl.float32) * gamma) * ((sx * rho) / sy) + zy
    tl.store(Output + index, _round_u8(affine).to(tl.uint8), valid)


def rmsnorm_u8(x, gamma, input_scale, input_zero, output_scale, output_zero, eps, *, out=None):
    """Quantize FP32 residual, normalize the quantized row, and emit affine U8."""
    if x.ndim != 2 or x.dtype != torch.float32 or not x.is_contiguous():
        raise ValueError("residual must be contiguous FP32 [M,D]")
    rows, width = x.shape
    if not 0 < width <= 32768:
        raise ValueError("D must be in [1,32768] for INT32 square sums")
    if (gamma.shape != (width,) or gamma.dtype != torch.float16
            or gamma.device != x.device or not gamma.is_contiguous()):
        raise ValueError("gamma must be contiguous FP16 [D] on the same device")
    if not all(math.isfinite(v) and v > 0 for v in (input_scale, output_scale, eps)):
        raise ValueError("scales and epsilon must be finite and positive")
    if not all(isinstance(v, int) and 0 <= v <= 255 for v in (input_zero, output_zero)):
        raise ValueError("zero points must be integers in [0,255]")
    if out is None:
        out = torch.empty_like(x, dtype=torch.uint8)
    elif (out.shape != x.shape or out.dtype != torch.uint8
          or out.device != x.device or not out.is_contiguous()):
        raise ValueError("out must be contiguous U8 [M,D] on the same device")
    if rows:
        _rmsnorm_u8[(rows,)](
            x, gamma, out, input_scale, input_zero, output_scale, output_zero, eps,
            width, triton.next_power_of_2(width), enable_fp_fusion=False,
        )
    return out
