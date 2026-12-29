"""M73. Separate the contraction shape from the width of a staged BF16 store."""
import torch
import triton
import triton.language as tl
from ffn_round import _bf


@triton.jit
def _stage_out(Y,Acc,CS,WS,r,c,valid,M:tl.constexpr,N:tl.constexpr,PARTS:tl.constexpr):
    # Each branch emits the exact BF16 consumed by the original merge.
    if PARTS==1:
        w=tl.load(WS+c+tl.arange(0,N))
        out=_bf(Acc.to(tl.float32)*CS[:,None]*w[None,:],True)
        tl.store(Y+r[:,None]*2048+c+tl.arange(0,N)[None,:],out,valid[:,None])
    else:
        a,b=tl.split(tl.trans(tl.reshape(Acc,(M,2,N//2)),(0,2,1)))
        _stage_out(Y,a,CS,WS,r,c,valid,M,N//2,PARTS//2)
        _stage_out(Y,b,CS,WS,r,c+N//2,valid,M,N//2,PARTS//2)


@triton.jit
def _group(X,W,S,U,Packet,Y,t,j,M:tl.constexpr,K:tl.constexpr,PARTS:tl.constexpr,LATE:tl.constexpr):
    off=t&65535
    ix=tl.arange(0,M)
    r=off+ix
    valid=ix<(t>>23)
    a=tl.where(valid,r,off)
    owner=(t>>16)&127
    col=j*256+tl.arange(0,256)
    k=tl.arange(0,K)
    x=X+a[:,None]*768+k[None,:]
    w=W+owner*2048*768+col[None,:]*768+k[:,None]
    z=tl.zeros((M,256),tl.int32)
    for p in range(0,768,K):
        z=tl.dot(tl.load(x+p),tl.load(w+p),z,out_dtype=tl.int32)
    scale=tl.load(S+a)
    if LATE:
        step=tl.load(U+owner*2048+col)
        v=_bf(z.to(tl.float32)*scale[:,None]*step[None,:],True)
        left,right=tl.split(tl.trans(tl.reshape(v,(M,2,128)),(0,2,1)))
        addr=Y+r[:,None]*2048+j*256+tl.arange(0,128)[None,:]
        tl.store(addr,left,valid[:,None])
        tl.store(addr+128,right,valid[:,None])
    else:
        _stage_out(Y,z,scale,U+owner*2048,r,j*256,valid,M,256,PARTS)


@triton.jit
def _staged(X,W,S,U,Packet,Y,K:tl.constexpr,PARTS:tl.constexpr,LATE:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//8)
    j=pid%8
    if (t>>23)>64:
        _group(X,W,S,U,Packet,Y,t,j,128,K,PARTS,LATE)
    elif (t>>23)>32:
        _group(X,W,S,U,Packet,Y,t,j,64,K,PARTS,LATE)
    elif t>0:
        _group(X,W,S,U,Packet,Y,t,j,32,K,PARTS,LATE)


# Same grid for every arm. 'short' trades the 16 B store for 2 B stores
# by asking the HCU compiler to keep the value on its producing lane.
CASES={
    "whole":(1,False,False,"mmac5-ds10"),
    "early":(2,False,False,"mmac5-ds10"),
    "late":(2,True,False,"mmac5-ds10"),
    "quarters":(4,False,False,"mmac5-ds10"),
    "short":(1,False,True,"mmac5-ds10"),
    "late_dflt":(2,True,False,"none"),
}


def stage(c,s,w,u,maps,key,ptr=None):
    out=c.new_empty((65536,2048),dtype=torch.bfloat16)
    parts,late,epi,wait=CASES[key]
    code=_staged[(639*8,)](c,w,s,u,maps[2],out,64,parts,late,num_warps=8,num_stages=2,
            enable_fp_fusion=False,sched_latency=wait,optimize_epilogue=epi)
    if ptr is not None: ptr["down"]=code
    return out


def study(*args):
    from ffn_compare import probes
    choices={k:lambda d,m,c,s,h,name=k:stage(c,s,d["dw"],d["dws"],m,name,h) for k in CASES}
    probes(*args,choices,False,"halves")
