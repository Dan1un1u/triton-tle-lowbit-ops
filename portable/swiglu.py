"""Shared SwiGLU and symmetric INT8 MoE tail."""

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_int8(Preactivation, Codes, Scale, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    base = Preactivation + row * WIDTH * 2
    gate = tl.load(base + col, valid, other=0).to(tl.float32)
    up = tl.load(base + WIDTH + col, valid, other=0).to(tl.float32)
    activation = (gate * tl.sigmoid(gate) * up).to(Preactivation.dtype.element_ty).to(tl.float32)
    scale = tl.max(tl.abs(activation), axis=0) * (1.0 / 127.0)
    ratio = activation / tl.where(scale > 0, scale, 1.0)
    ratio = tl.maximum(-127.0, tl.minimum(127.0, ratio))
    # The FP32 addition rounds the bounded ratio to an even integer.
    code = (ratio + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000
    tl.store(Codes + row * WIDTH + col, code.to(tl.int8), valid)
    tl.store(Scale + row, scale)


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
    if rows:
        _swiglu_int8[(rows,)](
            preactivation, codes, scale, width, triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
    return codes, scale
