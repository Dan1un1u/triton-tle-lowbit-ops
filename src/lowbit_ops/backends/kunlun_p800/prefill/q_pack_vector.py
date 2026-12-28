import torch
import triton
import triton.language as tl
from triton.experimental import tle

import q_pack_vector_payload
from quant_attention.tensors import QuantizedRows


@triton.jit
def quantize_vector(Source,Codes,Scales,Tile:tl.constexpr):
    tle.raw.call(q_pack_vector_payload.quantize_query_vector_pack,
                 (Source,Codes,Scales,tl.program_id(0),tl.full((),Tile,tl.int32)))


def pack_prefill_query_vector(query,tile=2048):
    assert query.dtype==torch.bfloat16 and query.shape==(8192,32,128)
    assert (8192*32)%tile==0 and tile%64==0
    source=query.contiguous()
    assert source.data_ptr()%64==0
    codes=torch.empty_like(source,dtype=torch.int8)
    scales=torch.empty(source.shape[:2],device=source.device,dtype=torch.float32)
    quantize_vector[(8192*32//tile,)](source,codes,scales,tile,enable_fp_fusion=False)
    return QuantizedRows(codes,scales,128,8)
