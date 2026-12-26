"""Stage byte-exact head-major K and the existing V operands in one device launch."""
import torch
import triton
import triton.language as tl
from triton.experimental import tle

from compact_full import key_tile


import expand_paged_kv_payload as payload


@triton.jit
def read_kv_pages(PageIds,Ks,Vs,Vc,Ko,Vo,Ref,History,Causal,Kc,Kr,
                  Pages:tl.constexpr,Padded:tl.constexpr,Start:tl.constexpr,
                  KsStride:tl.constexpr,VsStride:tl.constexpr,CodeStride:tl.constexpr,
                  KcStride:tl.constexpr):
    logical=tl.program_id(0)
    physical=tl.load(PageIds+logical,logical<Pages,other=-1).to(tl.int32)
    tle.raw.call(payload.expand_paged_kv_native,(
        Ks,Vs,Vc,Ko,Vo,Ref,History,Causal,physical,logical,
        tl.full((),Pages*128,tl.int32),tl.full((),Padded,tl.int32),tl.full((),Start,tl.int32),
        tl.full((),KsStride,tl.int32),tl.full((),VsStride,tl.int32),tl.full((),CodeStride,tl.int32),
        Kc,Kr,tl.full((),KcStride,tl.int32),
    ))


def expand_paged_kv(kpages,vpages,page_ids,history,causal,keys):
    pages=page_ids.numel()
    ctx=pages*128
    padded=history.size(1)
    start=padded-causal.size(1)
    tile=key_tile(ctx)
    # K is dense for exact-repair consumers. Only the V planes expose
    # 384-row rounding on the two short chunks.
    assert ctx in (8192,16384,24576,32768)
    assert padded==(ctx+tile-1)//tile*tile and start==(ctx-8192)//tile*tile
    assert kpages.page_scale_head_major and vpages.page_scale_head_major
    assert kpages.codes.shape[1:]==vpages.codes.shape[1:]==(128,4,128)
    assert kpages.codes.stride()[1:]==vpages.codes.stride()[1:]==(512,128,1)
    assert keys.shape==(4,ctx,128) and keys.is_contiguous() and keys.dtype==torch.int8
    ks=torch.empty((4,ctx),device=page_ids.device,dtype=torch.float32)
    vs=torch.empty_like(ks)
    v=torch.empty((4,ctx,128),device=page_ids.device,dtype=torch.bfloat16)
    read_kv_pages[(pages,)](page_ids,kpages.scales,vpages.scales,vpages.codes,ks,vs,v,history,causal,
                           kpages.codes,keys,pages,padded,start,kpages.scales.stride(0),
                           vpages.scales.stride(0),vpages.codes.stride(0)//4,kpages.codes.stride(0)//4,
                           enable_fp_fusion=False)
    return ks,vs,v
