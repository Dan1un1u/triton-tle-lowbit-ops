"""M170. Preserve one 256-wide MMAC chain, choose where to expose Gate/Up.

Do not change the expert storage, rounding, inverse, input pitch, output
order, task descriptors or the separate row quantizer. Column remapping
is undone in registers before giving the consumer its BF16 product.
"""
import torch
import triton
import triton.language as tl

from ffn_round import _bf,_inv


@triton.jit
def _halves(values,M:tl.constexpr,N:tl.constexpr):
    return tl.split(tl.trans(tl.reshape(values,(M,2,N//2)),(0,2,1)))


@triton.jit
def _weights(values,N:tl.constexpr):
    return tl.split(tl.trans(tl.reshape(values,(2,N//2)),(1,0)))


@triton.jit
def _store_product(g,h,S,Y,row,col,valid,N:tl.constexpr):
    x=g.to(tl.float32)
    z=_bf(x*h.to(tl.float32)*_inv(x,S,8),True)
    cols=col+tl.arange(0,N)
    tl.store(Y+row[:,None]*768+cols[None,:],z,valid[:,None])


@triton.jit
def _combine(ga,ua,sx,sg,su,S,Y,row,col,valid,N:tl.constexpr):
    g=_bf(ga.to(tl.float32)*sx[:,None]*sg[None,:],True)
    h=_bf(ua.to(tl.float32)*sx[:,None]*su[None,:],True)
    _store_product(g,h,S,Y,row,col,valid,N)


@triton.jit
def _one_pair(X,W,S,U,O,Y,t,j,M:tl.constexpr,MODE:tl.constexpr):
    i=tl.arange(0,M)
    row=(t&65535)+i
    e=(t>>16)&127
    valid=i<(t>>23)
    idx=tl.load(O+row,valid,0).to(tl.int32)//8
    c=tl.arange(0,256)
    if MODE==3:
        # Register bit 2 of the physical operand becomes bit 7 in the
        # concatenated logical Gate/Up panel. K remains contiguous.
        col=j*256+(c//8)*4+c%4+((c//4)%2)*128
    else:
        col=j*256+c
    k=tl.arange(0,64)
    x=X+idx[:,None]*2112+k[None,:]
    w=W+e*1536*2048+((col//16)*32768+(col%16)*64)[None,:]+k[:,None]
    a=tl.zeros((M,256),tl.int32)
    for offset in range(0,2048,64):
        a=tl.dot(tl.load(x+offset),tl.load(w+offset*16),a,out_dtype=tl.int32)
    sx=tl.load(S+idx)
    scale=tl.load(U+e*1536+col)
    if MODE==1:
        b=_bf(a.to(tl.float32)*sx[:,None]*scale[None,:],True)
        g,h=_halves(b,M,256)
        _store_product(g,h,S,Y,row,j*128,valid,128)
    else:
        if MODE==3:
            pair=tl.trans(tl.reshape(a,(M,32,2,4)),(0,1,3,2))
            columns=tl.trans(tl.reshape(scale,(32,2,4)),(0,2,1))
            ga,ua=tl.split(tl.reshape(pair,(M,128,2)))
            sg,su=tl.split(tl.reshape(columns,(128,2)))
        else:
            ga,ua=_halves(a,M,256)
            sg,su=_weights(scale,256)
        if MODE==2:
            g0,g1=_halves(ga,M,128)
            h0,h1=_halves(ua,M,128)
            s0,s1=_weights(sg,128)
            t0,t1=_weights(su,128)
            _combine(g0,h0,sx,s0,t0,S,Y,row,j*128,valid,64)
            _combine(g1,h1,sx,s1,t1,S,Y,row,j*128+64,valid,64)
        else:
            _combine(ga,ua,sx,sg,su,S,Y,row,j*128,valid,128)


@triton.jit
def _owned_product(X,W,S,U,O,Packet,Y,MODE:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//6)
    j=pid%6
    if (t>>23)>0:
        if (t>>23)>64:
            _one_pair(X,W,S,U,O,Y,t,j,128,MODE)
        elif (t>>23)<=32:
            _one_pair(X,W,S,U,O,Y,t,j,32,MODE)
        else:
            _one_pair(X,W,S,U,O,Y,t,j,64,MODE)


def gate(d,packet,mode,ptr=None):
    assert mode in (0,1,2,3) and d["x"].stride()==(2112,1)
    y=d["x"].new_empty((65536,768),dtype=torch.bfloat16)
    k=_owned_product[(639*6,)](d["x"],d["w"],d["xs"],d["ws"],d["order"],packet,y,
                              mode,num_warps=8,num_stages=2,enable_fp_fusion=False)
    if ptr is not None:ptr["gate"]=k
    return y
