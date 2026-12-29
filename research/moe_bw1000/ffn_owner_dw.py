"""M169. BF16 handoff without changing P16/K64 storage or Decode.

Transpose the two pairs of column bits *while reading* a 16-column
weight panel. Four adjacent logical outputs now belong to one MMAC lane.
Undo the permutation before any external access. Only the terminal store
differs between the ordinary and paired variants. No new weight bank.
"""
import torch
import triton
import triton.language as tl

from ffn_round import _bf
from ffn_scaled import _restore
from ffn_quarter_dw import _multiply


@triton.jit
def _flip(col):
    return (col//16)*16+(col%4)*4+(col//4)%4


@triton.jit
def _read_flipped(X,W,S,t,j,M:tl.constexpr):
    first=t&65535
    idx=tl.arange(0,M)
    row=first+idx
    valid=idx<(t>>23)
    read=tl.where(valid,row,first)
    e=(t>>16)&127
    col=j*256+_flip(tl.arange(0,256))
    k=tl.arange(0,64)
    base=X+read[:,None]*768+k[None,:]
    weights=W+e*2048*768+((col//16)*12288+(col%16)*64)[None,:]+k[:,None]
    a=tl.zeros((M,256),tl.int32)
    for p in range(0,768,64):
        a=tl.dot(tl.load(base+p),tl.load(weights+p*16),a,out_dtype=tl.int32)
    s=tl.load(S+read)
    return a,s,row,e,valid


@triton.jit
def _emit_bf(Y,A,S,U,row,first,valid,M:tl.constexpr,N:tl.constexpr,
             WIDTH:tl.constexpr,KIND:tl.constexpr):
    if N==WIDTH:
        z=_bf(_restore(A,S,U,M,N,1),True)
        if KIND!=0:
            group=tl.reshape(z,(M,N//16,4,4))
            v=tl.reshape(tl.trans(group,(0,1,3,2)),(M,N))
        else:
            v=z
        if KIND==2:
            lo,hi=tl.split(tl.reshape(v.to(tl.uint16,bitcast=True),(M,N//2,2)))
            packed=lo.to(tl.uint32)|(hi.to(tl.uint32)<<16)
            offset=row[:,None]*1024+first//2+tl.arange(0,N//2)[None,:]
            tl.store(Y.to(tl.pointer_type(tl.uint32))+offset,packed,valid[:,None])
        else:
            col=first+tl.arange(0,N)
            tl.store(Y+row[:,None]*2048+col[None,:],v,valid[:,None])
    else:
        x,y=tl.split(tl.trans(tl.reshape(A,(M,2,N//2)),(0,2,1)))
        left,right=tl.split(tl.trans(tl.reshape(U,(2,N//2)),(1,0)))
        _emit_bf(Y,x,S,left,row,first,valid,M,N//2,WIDTH,KIND)
        _emit_bf(Y,y,S,right,row,first+N//2,valid,M,N//2,WIDTH,KIND)


@triton.jit
def _project(X,W,S,U,Y,t,j,M:tl.constexpr,WIDTH:tl.constexpr,KIND:tl.constexpr):
    if KIND==0:
        a,s,row,e,valid=_multiply(X,W,S,t,j,M,16,64)
        u=tl.load(U+e*2048+j*256+tl.arange(0,256))
    else:
        a,s,row,e,valid=_read_flipped(X,W,S,t,j,M)
        u=tl.load(U+e*2048+j*256+_flip(tl.arange(0,256)))
    _emit_bf(Y,a,s,u,row,j*256,valid,M,256,WIDTH,KIND)


@triton.jit
def _owner_bf(X,W,S,U,Packet,Y,WIDTH:tl.constexpr,KIND:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//8)
    j=pid%8
    if (t>>23)>64:
        _project(X,W,S,U,Y,t,j,128,WIDTH,KIND)
    elif (t>>23)>32:
        _project(X,W,S,U,Y,t,j,64,WIDTH,KIND)
    elif t>0:
        _project(X,W,S,U,Y,t,j,32,WIDTH,KIND)


def run(c,w,s,u,packet,layout,ptr=None):
    width,kind=layout
    assert w._ffn_panel_mode==60 and width in (64,128) and kind in (0,1,2)
    y=c.new_empty((65536,2048),dtype=torch.bfloat16)
    k=_owner_bf[(639*8,)](c,w,s,u,packet,y,width,kind,num_warps=8,num_stages=2,
                          sched_latency="mmac5-ds10",enable_fp_fusion=False)
    if ptr is not None:ptr["down"]=k
    return y
