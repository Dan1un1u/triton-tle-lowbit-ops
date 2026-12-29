"""M96. Cross W residency with delayed narrow stores on wide Down CTAs.
K64 is consumed by the same instructions for all versions. Use only the
layouts whose Decode consumer is covered separately in M85.
"""
import time
import torch
import triton
import triton.language as tl

from ffn_halves import _stage_out,stage
from ffn_shared_dw import LAYOUTS,panel,recover
from ffn_compare import probes


@triton.jit
def _multiply(X,W,S,t,j,M:tl.constexpr,P:tl.constexpr,L:tl.constexpr):
    first=t&65535
    i=tl.arange(0,M)
    row=first+i
    valid=i<(t>>23)
    read=tl.where(valid,row,first)
    e=(t>>16)&127
    col=j*256+tl.arange(0,256)
    k=tl.arange(0,64)
    x=X+read[:,None]*768+k[None,:]
    w=W+e*2048*768+((col//P)*(P*768)+(col%P)*L)[None,:]+k[:,None]
    a=tl.zeros((M,256),tl.int32)
    for p in range(0,768,64):
        if L==64:
            v=p*P
        else:
            # Valid for L=128 and a 64-element K increment, including
            # the second half of a physical panel. See M95 and M106.
            v=tl.multiple_of((p//L)*(L*P)+p%L,64)
        a=tl.dot(tl.load(x+p),tl.load(w+v),a,out_dtype=tl.int32)
    s=tl.load(S+read)
    return a,s,row,e,valid


@triton.jit
def _quarter(X,W,S,U,Y,t,j,M:tl.constexpr,P:tl.constexpr,L:tl.constexpr):
    a,s,row,e,valid=_multiply(X,W,S,t,j,M,P,L)
    _stage_out(Y,a,s,U+e*2048,row,j*256,valid,M,256,4)


@triton.jit
def _store4(X,W,S,U,Packet,Y,P:tl.constexpr,L:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//8)
    j=pid%8
    if (t>>23)>64:
        _quarter(X,W,S,U,Y,t,j,128,P,L)
    elif (t>>23)>32:
        _quarter(X,W,S,U,Y,t,j,64,P,L)
    elif t>0:
        _quarter(X,W,S,U,Y,t,j,32,P,L)


def run(c,w,s,u,packet,mode,ptr=None):
    p,k=(1,64) if mode==18 else LAYOUTS[mode]
    out=c.new_empty((65536,2048),dtype=torch.bfloat16)
    obj=_store4[(639*8,)](c,w,s,u,packet,out,p,k,num_warps=8,num_stages=2,
             sched_latency="mmac5-ds10",enable_fp_fusion=False)
    if ptr is not None: ptr["down"]=obj
    return out


def study(paths,r,args,load,oracle,check):
    modes=(18,19,20,21,60,61,62,63) if args.packet64 else (18,20,21,24,25)
    views={}
    def prepare(path):
        views.clear()
        d=load(path)
        for mode in modes:
            torch.cuda.synchronize()
            start=time.perf_counter()
            v=views[mode]=panel(d["dw"],mode)
            torch.cuda.synchronize()
            r.setdefault("pack_s",{}).setdefault(str(mode),[]).append(time.perf_counter()-start)
            assert torch.equal(recover(v,mode),d["dw"])
        assert torch.equal(views[18],d["dw"])
        return d
    cases={str(m):lambda d,meta,c,s,ptr,i=m:run(c,views[i],s,d["dws"],meta[2],i,ptr) for m in modes}
    cases["quarters"]=lambda d,meta,c,s,ptr:stage(c,s,d["dw"],d["dws"],meta,"quarters",ptr)
    r["layouts"]={m:LAYOUTS[m] for m in modes}
    r.update(pack_s={},alignment=64)
    probes(paths,r,args,prepare,oracle,check,cases,False,"packet64" if args.packet64 else "quarters")
