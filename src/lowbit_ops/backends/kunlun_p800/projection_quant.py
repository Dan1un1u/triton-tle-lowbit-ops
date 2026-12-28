"""Packed row quantization for BF16 activation in P800 output projection."""
from functools import cache
import os

import torch
import triton
import triton.language as tl

from portable.rmsnorm import _unpack_bf16_word
from quant_attention.tensors import QuantizedRows


@triton.jit
def encode_o_activation(source, codes, scales, ROWS:tl.constexpr, WIDTH:tl.constexpr,
                        TILE:tl.constexpr, EXACT_DIV:tl.constexpr):
    start=tl.program_id(0)*TILE
    shape:tl.constexpr=(ROWS,WIDTH//2)
    strides:tl.constexpr=(WIDTH//2,1)
    offsets=(start,0)
    block:tl.constexpr=(TILE,WIDTH//2)
    order:tl.constexpr=(1,0)
    view=tl.make_block_ptr(source.to(tl.pointer_type(tl.uint32)),shape,strides,offsets,block,order)
    n=tl.load(view)
    mag=n & 0x7FFF7FFF
    upper=(mag>>16).to(tl.int32)
    lower=(mag&0xFFFF).to(tl.int32)
    bits=tl.max(tl.maximum(lower,upper),axis=1)
    peak=(bits<<16).to(tl.float32,bitcast=True)
    scale=tl.where(peak==0,1.0,peak/127.0)
    lo,hi=_unpack_bf16_word(n)
    if EXACT_DIV:
        a=tl.div_rn(lo,scale[:,None])
        b=tl.div_rn(hi,scale[:,None])
    else:
        inverse=1.0/scale
        a=lo*inverse[:,None]
        b=hi*inverse[:,None]
    a=tl.maximum(-127.0,tl.minimum(127.,a))
    b=tl.maximum(-127.0,tl.minimum(127.,b))
    low=((a+12582912.0).to(tl.uint32,bitcast=True)-0x4B400000)&255
    high=((b+12582912.0).to(tl.uint32,bitcast=True)-0x4B400000)&255
    out=tl.make_block_ptr(codes.to(tl.pointer_type(tl.uint16)),shape,strides,offsets,block,order)
    tl.store(out,(low|(high<<8)).to(tl.uint16))
    tl.store(scales+start+tl.arange(0,TILE),scale)



def try_encode_decode_o_activation(value):
    """Return per-token INT8 activation for the single-token O projection."""
    if (value.shape != (1, 4096) or value.device.type != "cuda" or value.dtype != torch.bfloat16
            or not value.is_contiguous() or value.data_ptr() % 4
            or os.environ.get("FLAGOS_P800_DECODE_O_ACT_QUANT") != "1"):
        return None

    codes = torch.empty_like(value, dtype=torch.int8)
    scales = torch.empty((1,), device=value.device, dtype=torch.float32)
    encode_o_activation[(1,)](
        value, codes, scales, 1, 4096, 1, True, enable_fp_fusion=False, per_op_decision=False,
    )
    return QuantizedRows(codes, scales, 4096, 8)



@cache
def _prefill_vector_quant():
    from triton.experimental import tle
    from . import projection_quant_payloads

    @triton.jit
    def encode_prefill_o_vector(value, codes, scales):
        tle.raw.call(projection_quant_payloads.encode_o_vector_inv, (
            value, codes, scales, tl.program_id(0), tl.full((), 8192, tl.int32),
            tl.full((), 64, tl.int32),
        ))

    return encode_prefill_o_vector


@cache
def _prefill_row_cache():
    from triton.experimental import tle
    from . import projection_quant_payloads

    @triton.jit
    def encode_cached_prefill_o_vector(value, codes, scales):
        tle.raw.call(projection_quant_payloads.row_interleaved, (
            value, codes, scales, tl.program_id(0), tl.full((), 8192, tl.int32),
            tl.full((), 64, tl.int32),
        ))

    return encode_cached_prefill_o_vector


def try_encode_prefill_o_activation(value):
    """Stream BF16 O-projection rows through the P800 vector kernel."""
    if (value.shape != (8192, 4096) or value.device.type != "cuda" or value.dtype != torch.bfloat16
            or not value.is_contiguous() or value.data_ptr() % 64
            or os.environ.get("FLAGOS_P800_PREFILL_O_ACT_VECTOR") != "1"):
        return None
    from .raw_prefill import raw_prefill_available

    if not raw_prefill_available():
        return None
    codes = torch.empty_like(value, dtype=torch.int8)
    scales = torch.empty(8192, device=value.device, dtype=torch.float32)
    from pv_features import PREFIX_IO
    if PREFIX_IO & 4:
        from .portable_runtime import _count
        _prefill_row_cache()[(128,)](value, codes, scales, enable_fp_fusion=False)
        _count("prefill_o_half_row",8192)
    else:
        _prefill_vector_quant()[(128,)](value, codes, scales, enable_fp_fusion=False)
    return QuantizedRows(codes, scales, 4096, 8)
