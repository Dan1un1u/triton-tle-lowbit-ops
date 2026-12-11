"""Preserve BF16 RNE before dynamic INT8 encoding of the FP32 activation."""
import torch
import triton
import triton.language as tl
from triton.experimental import tle

import quant_monotonic_peak_payload


@triton.jit
def _encode(source, code, scale, ROWS: tl.constexpr, TILE: tl.constexpr):
    tle.raw.call(quant_monotonic_peak_payload.encode_monotonic_peak,
                 (source,code,scale,tl.full((),ROWS,tl.int32),tl.program_id(0),tl.full((),TILE,tl.int32)))


def quantize(activation,tile=512):
    rows,width=activation.shape
    assert width==768 and activation.dtype==torch.float32 and activation.is_contiguous()
    codes=torch.empty((rows,width),dtype=torch.int8,device=activation.device)
    scales=torch.empty(rows,dtype=torch.float32,device=activation.device)
    _encode[(triton.cdiv(rows,tile),)](activation,codes,scales,rows,tile,enable_fp_fusion=False)
    return codes,scales
