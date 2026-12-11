from functools import lru_cache
from threading import get_ident
from compact_full import key_tile

import torch
import triton
import triton.language as tl
from triton.experimental import tle


import expand_paged_pv_payload

@triton.jit
def read_pages(PageIds, Ks, Vs, Vc, Ko, Vo, Ref, History, Causal,
               Pages:tl.constexpr, Padded:tl.constexpr, Start:tl.constexpr,
               KsStride:tl.constexpr, VsStride:tl.constexpr, CodeStride:tl.constexpr):
    logical=tl.program_id(0)
    physical=tl.load(PageIds+logical,logical<Pages,other=-1).to(tl.int32)
    tle.raw.call(expand_paged_pv_payload.expand_paged_pv_native,(
        Ks,Vs,Vc,Ko,Vo,Ref,History,Causal,physical,logical,
        tl.full((),Pages*128,tl.int32),tl.full((),Padded,tl.int32),tl.full((),Start,tl.int32),
        tl.full((),KsStride,tl.int32),tl.full((),VsStride,tl.int32),tl.full((),CodeStride,tl.int32),
    ))


def allocate_pv(device,ctx,tile=384):
    padded=(ctx+tile-1)//tile*tile
    start=(ctx-8192)//tile*tile
    history=torch.empty((4,padded,160),device=device,dtype=torch.float16)
    causal=torch.empty((4,padded-start,160),device=device,dtype=torch.float16)
    for values,padding_start,factor in ((history,ctx,1.),(causal,ctx-start,16.)):
        values[:,padding_start:,:].zero_()
        values[:,padding_start:,128]=factor
    return history,causal


def expand_paged_pv(kpages,vpages,page_ids,history,causal):
    pages=page_ids.numel()
    ctx=pages*128
    padded=history.size(1)
    start=padded-causal.size(1)
    tile = key_tile(ctx)
    assert ctx in (8192,16384,24576,32768) and padded==(ctx+tile-1)//tile*tile and start==(ctx-8192)//tile*tile
    assert kpages.page_scale_head_major and vpages.page_scale_head_major
    ks=torch.empty((4,ctx),device=page_ids.device,dtype=torch.float32)
    vs=torch.empty_like(ks)
    v=torch.empty((4,ctx,128),device=page_ids.device,dtype=torch.bfloat16)
    read_pages[(padded//128 if ctx>=24576 else pages,)](
        page_ids,kpages.scales,vpages.scales,vpages.codes,ks,vs,v,history,causal,pages,padded,start,
        kpages.scales.stride(0),vpages.scales.stride(0),vpages.codes.stride(0)//4,
        enable_fp_fusion=False,
    )
    return ks,vs,v

@lru_cache(maxsize=8)
def _resident_paged_pv(device,ctx,tile,stream,worker):
    return allocate_pv(device,ctx,tile)


def resident_paged_pv(device,ctx):
    tile = key_tile(ctx)
    if ctx >= 24576:
        from compact_full import RESIDENT_WORKSPACE_CONTEXTS, _resident_workspace

        if ctx in RESIDENT_WORKSPACE_CONTEXTS:
            padded = (ctx + tile - 1) // tile * tile
            start = (ctx - 8192) // tile * tile
            stream = torch.cuda.current_stream(device).cuda_stream
            _, _, history, causal, _ = _resident_workspace(device,padded,start,ctx,stream,get_ident())
            return history, causal
    return _resident_paged_pv(device,ctx,tile,torch.cuda.current_stream(device).cuda_stream,get_ident())
