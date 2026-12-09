"""Quantize the activation rows consumed by the S5000 W8A8 projections."""

import torch
import triton
import triton.language as tl

@triton.jit
def _round_int8_rne(value, scale):
    scaled = tl.div_rn(value, scale)
    saturated = tl.maximum(-127.0, tl.minimum(127.0, scaled))
    # FP32 spacing is one in this interval. Adding the offset rounds
    # the value to an integer with round-to-nearest-even.
    offset = saturated + 12582912.0
    return (offset.to(tl.int32, bitcast=True) - 0x4B400000).to(tl.int8)


@triton.jit
def _s5000_quantize_activation(source, codes, scales, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    offset = row * WIDTH + cols
    value = tl.load(source + offset).to(tl.float32)
    maximum = tl.max(tl.abs(value), axis=0)
    scale = tl.where(maximum > 0.0, maximum * (1.0 / 127.0), 1.0)
    tl.store(codes + offset, _round_int8_rne(value, scale))
    tl.store(scales + row, scale)


def quantize_activation(rows, *, num_warps=4):
    codes = torch.empty_like(rows, dtype=torch.int8)
    scales = torch.empty(rows.size(0), dtype=torch.float32, device=rows.device)
    _s5000_quantize_activation[(rows.size(0),)](rows, codes, scales, rows.size(1), num_warps=num_warps)
    return codes, scales
