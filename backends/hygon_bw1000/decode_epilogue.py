"""Combine eight expert results while preserving the BF16 Down boundary."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_down_and_combine(
    X, W, XS, WS, IDs, Weights, Out, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
    FACTOR: tl.constexpr,
):
    column=tl.program_id(0)*TILE_N+tl.arange(0,TILE_N)
    route=tl.arange(0,8)
    lane=tl.arange(0,TILE_K)
    expert=tl.load(IDs+route).to(tl.int32)
    xptr=X.to(tl.pointer_type(tl.int32))+route[:,None]*192+lane[None,:]
    wptr=W.to(tl.pointer_type(tl.int32))+(expert[:,None,None]*2048+column[None,:,None])*192+lane[None,None,:]
    acc=tl.zeros((8,TILE_N,TILE_K),tl.int32)
    SEGMENTS: tl.constexpr=(192+TILE_K-1)//TILE_K
    for s in tl.static_range(SEGMENTS):
        offset=s*TILE_K
        x=tl.load(xptr+offset,offset+lane[None,:]<192,0)
        w=tl.load(wptr+offset,offset+lane[None,None,:]<192,0)
        acc=tl.inline_asm_elementwise(
            "v_dot4_i32_i8 $0, $1, $2, $3",constraints="=v,v,v,v",
            args=[w,x[:,None,:],acc],dtype=tl.int32,is_pure=True,pack=1,
        )
    sx=tl.load(XS+route).to(tl.float32)
    sw=tl.load(WS+expert[:,None]*2048+column[None,:]).to(tl.float32)
    down=(tl.sum(acc,axis=2).to(tl.float32)*sx[:,None]*sw).to(tl.bfloat16).to(tl.float32)
    weighted=down*tl.load(Weights+route).to(tl.float32)[:,None]
    tl.store(Out+column,tl.sum(weighted,axis=0)*FACTOR)


def down_and_combine(x,w,xs,ws,ids,weights,*,factor=1.0,tile_n=8,tile_k=128,warps=4):
    out=torch.empty((1,2048),device=x.device,dtype=torch.bfloat16)
    _decode_down_and_combine[(2048//tile_n,)](
        x,w,xs,ws,ids,weights,out,tile_n,tile_k,factor,
        num_warps=warps,enable_fp_fusion=False,
    )
    return out
