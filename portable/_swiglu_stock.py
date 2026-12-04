"""Shared SwiGLU and symmetric INT8 MoE tail."""

from functools import cache

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_values(base, valid, width: tl.constexpr):
    gate = tl.load(base, valid, other=0).to(tl.float32)
    up = tl.load(base + width, valid, other=0).to(tl.float32)
    return (gate * tl.sigmoid(gate) * up).to(base.dtype.element_ty).to(tl.float32)


@triton.jit
def _swiglu_codes(value, scale):
    ratio = value / tl.where(scale > 0, scale, 1.0)
    ratio = tl.maximum(-127.0, tl.minimum(127.0, ratio))
    # The FP32 addition rounds the bounded ratio to an even integer.
    return ((ratio + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000).to(tl.int8)


@triton.jit
def _swiglu_int8(Preactivation, Codes, Scale, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    value = _swiglu_values(Preactivation + row * WIDTH * 2 + col, valid, WIDTH)
    scale = tl.max(tl.abs(value), axis=0) * (1.0 / 127.0)
    tl.store(Codes + row * WIDTH + col, _swiglu_codes(value, scale), valid)
    tl.store(Scale + row, scale)


@triton.jit
def _swiglu_int8_width384(Preactivation, Codes, Scale):
    col = tl.arange(0, 128)
    for step in tl.range(2, num_stages=1, loop_unroll_factor=1):
        row = tl.program_id(0) + step * tl.num_programs(0)
        base = Preactivation + row * 768 + col
        first = _swiglu_values(base, True, 384)
        second = _swiglu_values(base + 128, True, 384)
        third = _swiglu_values(base + 256, True, 384)
        maximum = tl.maximum(tl.abs(first), tl.maximum(tl.abs(second), tl.abs(third)))
        scale = tl.max(maximum, axis=0) * (1.0 / 127.0)
        dest = Codes + row * 384 + col
        tl.store(dest, _swiglu_codes(first, scale))
        tl.store(dest + 128, _swiglu_codes(second, scale))
        tl.store(dest + 256, _swiglu_codes(third, scale))
        tl.store(Scale + row, scale)


@cache
def _is_t150(device):
    return device.type == "cuda" and torch.cuda.get_device_name(device) == "Iluvatar BI-V150"


def swiglu_int8(preactivation, *, out=None):
    """Round to the input dtype, then return INT8 codes and FP32 row scales."""
    if (preactivation.ndim != 2 or preactivation.dtype not in (torch.float16, torch.bfloat16)
            or not preactivation.is_contiguous()):
        raise ValueError("SwiGLU expects contiguous FP16/BF16 [M,2H]")
    rows, columns = preactivation.shape
    if columns == 0 or columns % 2:
        raise ValueError("SwiGLU requires two equal nonempty halves")
    width = columns // 2
    device = preactivation.device
    if out is None:
        codes = torch.empty((rows, width), device=device, dtype=torch.int8)
        scale = torch.empty(rows, device=device, dtype=torch.float32)
    else:
        codes, scale = out
        if (codes.shape != (rows, width) or codes.dtype != torch.int8
                or scale.shape != (rows,) or scale.dtype != torch.float32
                or codes.device != device or scale.device != device
                or not codes.is_contiguous() or not scale.is_contiguous()):
            raise ValueError("out must contain contiguous INT8 [M,H] and FP32 [M] on the same device")
    if rows == 65536 and width == 384 and preactivation.dtype == torch.bfloat16 and _is_t150(device):
        _swiglu_int8_width384[(rows // 2,)](preactivation, codes, scale, num_warps=1, enable_fp_fusion=False)
    elif rows:
        _swiglu_int8[(rows,)](
            preactivation, codes, scale, width, triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
    return codes, scale
