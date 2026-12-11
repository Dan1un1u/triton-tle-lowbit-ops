import torch
import triton
import triton.language as tl
from triton.experimental import tle
from . import native_decode_count_payload as payload

@triton.jit
def _count_native(page_ids,lengths,counts,logical_pages:tl.constexpr,pages:tl.constexpr):
    tle.raw.call(payload.decode_page_counts_native,(
        page_ids,lengths,counts,tl.program_id(0),tl.full((),logical_pages,tl.int32),
        tl.full((),pages,tl.int32),
    ))

def native_page_counts(table,length,pages,page_size):
    assert table.dtype==length.dtype==torch.int32 and table.is_contiguous()
    assert length.numel()==1 and page_size==128 and 0<table.numel()<=260
    out=torch.empty((pages,page_size),device=table.device,dtype=torch.float32)
    _count_native[(triton.cdiv(pages,8),)](table,length,out,table.numel(),pages,
        enable_fp_fusion=False)
    return out
