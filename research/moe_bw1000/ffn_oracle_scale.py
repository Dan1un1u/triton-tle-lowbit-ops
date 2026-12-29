"""M94. Is it worth solving the inter-CTA scale dependency?

Never imported by the live worker. The observation of the final scale
(including its reciprocal in mode 2) is intentionally free in this probe.
"""
import torch
import triton
import triton.language as tl

from ffn_round import _bf,_inv
from portable.swiglu import _swiglu_round_codes
from ffn_one_scale import crossover
from ffn_candidate import project
import ffn_ops as ops


@triton.jit
def _produce(X,W,S,U,O,Y,T,I,t,j,M:tl.constexpr,HOW:tl.constexpr):
    n=t>>23
    e=(t>>16)&127
    r=tl.arange(0,M)
    row=(t&65535)+r
    col=j*256+tl.arange(0,256)
    k=tl.arange(0,64)
    ix=tl.load(O+row,r<n,0).to(tl.int32)//8
    x=X+ix[:,None]*2048+k[None,:]
    w=W+e*1536*2048+((col//16)*32768+(col%16)*64)[None,:]+k[:,None]
    a=tl.zeros((M,256),tl.int32)
    for p in range(0,2048,64):
        a=tl.dot(tl.load(x+p),tl.load(w+p*16),a,out_dtype=tl.int32)
    sx=tl.load(S+ix)
    sw=tl.load(U+e*1536+col)
    v=_bf(a.to(tl.float32)*sx[:,None]*sw[None,:],True).to(tl.float32)
    gate,up=tl.split(tl.trans(tl.reshape(v,(M,2,128)),(0,2,1)))
    h=_bf(gate*up*_inv(gate,S,8),True)
    out=Y+row[:,None]*768+(j*128+tl.arange(0,128))[None,:]
    if HOW==0:
        tl.store(out,h,r[:,None]<n)
    else:
        scale=tl.load(T+row,r<n,0.)
        safe=tl.where(scale>0.,scale,1.)
        if HOW==2:
            inv=tl.load(I+row,r<n,1.)
        else:
            inv=1./safe
        value=h.to(tl.float32)
        estimate=value*inv[:,None]
        q=tl.fma(tl.fma(-estimate,safe[:,None],value),inv[:,None],estimate)
        tl.store(out,_swiglu_round_codes(q),r[:,None]<n)


@triton.jit
def _known(X,W,S,U,O,Packet,Y,T,I,HOW:tl.constexpr):
    i=tl.program_id(0)
    t=tl.load(Packet+i//6)
    n=t>>23
    if n>64:
        _produce(X,W,S,U,O,Y,T,I,t,i%6,128,HOW)
    elif n>32:
        _produce(X,W,S,U,O,Y,T,I,t,i%6,64,HOW)
    elif n>0:
        _produce(X,W,S,U,O,Y,T,I,t,i%6,32,HOW)


CASES=dict(mirror=0,known_scale=1,known_both=2)


def produce(d,meta,key,ptr=None,poison=False):
    if key=="tier61": return ops.encode(project(d,meta,key))
    mode=CASES[key]
    out=torch.empty_like(d["mid"],dtype=torch.int8 if mode else torch.bfloat16)
    if poison: out.fill_(-128 if mode else float("nan"))
    # No hidden input conversion or implicit copies in the graph.
    scale=d["scale"]
    assert scale.is_contiguous()
    h=_known[(639*6,)](d["x"],d["w"],d["xs"],d["ws"],d["order"],meta[2],out,scale,
                      d["known_inverse"] if mode==2 else None,
                      mode,num_warps=8,num_stages=2,enable_fp_fusion=False)
    if ptr is not None: ptr.append(h)
    return (out,scale) if mode else ops.encode(out)


def study(paths,r,args,load,oracle,check):
    def inputs(path):
        d=load(path)
        step=d["scale"]
        d["known_inverse"]=torch.reciprocal(torch.where(step>0,step,1.))
        return d
    r.update(ineligible=True,omitted="exact final scale and optionally reciprocal known before the projection")
    crossover(paths,r,args,inputs,oracle,check,CASES,produce,"known")
