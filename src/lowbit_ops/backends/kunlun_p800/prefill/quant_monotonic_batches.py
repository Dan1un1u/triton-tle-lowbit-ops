"""SwiGLU FP32-to-INT8 encoding with alternative local-buffer traffic."""
import torch
import triton
import triton.language as tl
from triton.experimental import tle

import quant_monotonic_batches_payload as payload


@triton.jit
def _encode(Source, Codes, Scales, ROWS: tl.constexpr, TILE: tl.constexpr,
            PAIR_ROWS: tl.constexpr):
    arguments = (Source, Codes, Scales, tl.full((), ROWS, tl.int32),
                 tl.program_id(0), tl.full((), TILE, tl.int32))
    if PAIR_ROWS:
        tle.raw.call(payload.encode_row_pairs, arguments)
    else:
        tle.raw.call(payload.encode_prefetched_rows, arguments)


@triton.jit
def _encode_bounded(Source, Codes, Scales, Sizes, ROWS: tl.constexpr, TILE: tl.constexpr):
    live = tl.minimum(tl.load(Sizes) * 128 + tl.load(Sizes + 1) * 64, ROWS)
    tle.raw.call(payload.encode_row_pairs, (
        Source, Codes, Scales, live, tl.program_id(0), tl.full((), TILE, tl.int32),
    ))


def quantize_batches(values, *, pair_rows, device_sizes=None):
    rows, width = values.shape
    assert width == 768 and values.dtype == torch.float32 and values.is_contiguous()
    codes = torch.empty((rows,width), device=values.device, dtype=torch.int8)
    scales = torch.empty(rows, device=values.device, dtype=torch.float32)
    tile = 384
    grid = (triton.cdiv(rows,tile),)
    if device_sizes is None:
        _encode[grid](values,codes,scales,rows,tile,pair_rows,enable_fp_fusion=False)
    else:
        assert pair_rows and device_sizes.dtype == torch.int32 and device_sizes.shape == (2,)
        _encode_bounded[grid](values,codes,scales,device_sizes,rows,tile,enable_fp_fusion=False)
    return codes, scales
