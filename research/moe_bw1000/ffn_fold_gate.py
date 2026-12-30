"""M221. Register-resident, bitwise BF16 transport over six Gate/Up pairs.

The two halves are paired inside each producing thread. No exponent or
mantissa is dropped. MxN=128x256 and all six groups have one CTA owner.
"""
import torch
import triton
import triton.language as tl
from ffn_peak_carry import _product
from portable.swiglu import _swiglu_round_codes
import ffn_ops as ops


@triton.jit
def _tile_pack(v, SHIFT:tl.constexpr):
    lo,hi=tl.split(tl.trans(tl.reshape(v,(128,64//SHIFT,2,SHIFT)),(0,1,3,2)))
    a=tl.reshape(lo,(128,64)).to(tl.uint16,bitcast=True).to(tl.uint32)
    b=tl.reshape(hi,(128,64)).to(tl.uint16,bitcast=True).to(tl.uint32)
    x=a|(b<<16)
    return tl.inline_asm_elementwise("",constraints="=v,0",args=[x],
                                    dtype=tl.uint32,is_pure=False,pack=1)

@triton.jit
def _encode_half(x,step):
    v=x.to(tl.bfloat16,bitcast=True).to(tl.float32)
    inv=1./step
    q=v*inv[:,None]
    q=tl.fma(tl.fma(-q,step[:,None],v),inv[:,None],q)
    return _swiglu_round_codes(q)

@triton.jit
def _all(X,W,S,U,O,P,Y,Steps,SHIFT:tl.constexpr,LOCAL:tl.constexpr,PART:tl.constexpr):
    tl.static_assert(PART==6)
    t=tl.load(P+tl.program_id(0))
    if (t>>23)>0:
        rows=(t&65535)+tl.arange(0,128)
        live=tl.arange(0,128)<(t>>23)
        buf=()
        if LOCAL:
            peak=tl.full((128,),0,tl.uint32)
        else:
            joint=tl.full((128,64),0,tl.uint32)
        for j in tl.static_range(0,PART):
            v=_product(X,W,S,U,O,t,j,128)
            b=_tile_pack(v,SHIFT)
            buf=buf+(b,)
            x=tl.maximum(b&32767,(b>>16)&32767)
            if LOCAL:
                peak=tl.maximum(peak,tl.max(x,axis=1))
            else:
                joint=tl.maximum(joint,x)
        if not LOCAL:
            peak=tl.max(joint,axis=1)
        step=peak.to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)*(1./127.)
        tl.store(Steps+rows,step,live)
        safe=tl.where(step>0.,step,1.)
        for j in tl.static_range(0,PART):
            low=_encode_half(buf[j].to(tl.uint16),safe)
            high=_encode_half((buf[j]>>16).to(tl.uint16),safe)
            h=tl.trans(tl.reshape(tl.join(low,high),(128,64//SHIFT,SHIFT,2)),(0,1,3,2))
            tl.store(Y+rows[:,None]*768+(j*128+tl.arange(0,128))[None,:],
                tl.reshape(h,(128,128)),live[:,None])


@triton.jit
def _emit(X,W,S,U,O,P,H,MODE:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(P+(pid if MODE else pid//6))
    if (t>>23)>0:
        rows=(t&65535)+tl.arange(0,128)
        live=tl.arange(0,128)<(t>>23)
        col=tl.arange(0,128)
        for i in tl.static_range(0,6 if MODE else 1):
            j=i if MODE else pid%6
            v=_product(X,W,S,U,O,t,j,128)
            tl.store(H+rows[:,None]*768+(j*128+col)[None,:],v,live[:,None])


OWNER={k:(k,0,0) for k in ("base","issue","all128","one","local","joint")}


def packed(a,packet,key,handles,poison):
    grid=639
    args=(a["x"],a["w"],a["xs"],a["ws"],a["order"],packet)
    h=None
    if key in ("all128","one"):
        h=torch.empty_like(a["mid"],dtype=torch.bfloat16)
        if poison:h.fill_(float("nan"))
        handle=_emit[(grid if key=="one" else grid*6,)](*args,h,key=="one",
                               num_warps=8,num_stages=2,enable_fp_fusion=False)
        c,s=ops.encode(h,handles)
    else:
        assert key in ("local","joint")
        c=torch.empty_like(a["mid"])
        s=torch.empty_like(a["scale"])
        if poison:
            c.fill_(-128)
            s.fill_(float("nan"))
        handle=_all[(grid,)](*args,c,s,64,key=="local",6,
                            num_warps=8,num_stages=2,enable_fp_fusion=False)
    if handles is not None:
        handles[key]=handle
        assert not handle.n_spills,(key,handle.n_spills)
    return c,s,None,None,h
