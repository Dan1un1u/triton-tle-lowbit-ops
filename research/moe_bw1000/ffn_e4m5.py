"""M181. Ten bits per channel, no cross-column reductions.

Communicate I * weight_scale with a 4-bit exponent and 5-bit mantissa.
The receiving kernel restores the original FP32 per-route activation scale.
The public BF16 model is unaffected. An explicit alternative wire contract.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _packet10(Y,H,A,W,row,first,valid,M:tl.constexpr,N:tl.constexpr,T:tl.constexpr):
    tl.static_assert(T==10 or T==14)
    BIAS:tl.constexpr=(127+T-15)<<23
    LOWER:tl.constexpr=0.03125 if T==10 else 0.5
    # Below twice LOWER, remap the subnormal grid to the preceding bin.
    # The affine expression rounds once to FP32. Ties thereafter go up.
    x=A.to(tl.float32)*W[None,:]
    z=tl.abs(x)
    h=tl.maximum(z,tl.fma(z,0.5,LOWER))
    mag=tl.minimum(((h.to(tl.int32,bitcast=True)-BIAS)+131072)>>18,511)
    raw=mag|((x.to(tl.int32,bitcast=True)>>22)&512)
    v=tl.trans(tl.reshape(raw,(M,N//16,4,4)),(0,1,3,2))
    p,q=tl.split(tl.reshape(v,(M,N//4,2,2)))
    a,c=tl.split(p)
    b,d=tl.split(q)
    slot=row[:,None]*512+first//4+tl.arange(0,N//4)[None,:]
    word=(a&255)|((b&255)<<8)|((c&255)<<16)|((d&255)<<24)
    high=(a>>8)|((b>>8)<<2)|((c>>8)<<4)|((d>>8)<<6)
    tl.store(Y.to(tl.pointer_type(tl.int32))+slot,word,valid[:,None])
    tl.store(H+slot,high.to(tl.uint8),valid[:,None])


@triton.jit
def _return10(q,H,Step,row,col,T:tl.constexpr):
    scale=tl.load(Step+row)
    h=tl.load(H+row*512+col//4).to(tl.int32)
    code=q.to(tl.int32)|(((h>>((col&3)*2))&3)<<8)
    BIAS:tl.constexpr=(127+T-15)<<23
    DELTA:tl.constexpr=0.0625 if T==10 else 1.
    mag=((code&511)*262144+BIAS).to(tl.float32,bitcast=True)
    exact=tl.minimum(mag,tl.fma(mag,2.,-DELTA))
    bits=exact.to(tl.uint32,bitcast=True)|((code.to(tl.uint32)&512)<<22)
    return bits.to(tl.float32,bitcast=True)*scale


def normalized(d):
    """Rebuild each expert projection independently, checking both parent steps."""
    from moe_replay import integer_mm
    matrix=torch.empty_like(d["down"],dtype=torch.float32)
    off=0
    for expert,n in enumerate(d["counts"].tolist()):
        if not n:
            continue
        part=slice(off,off+n)
        dots=integer_mm(d["mid"][part],d["dw"][expert])
        s=d["scale"].view(-1,1)[part]
        w=d["dws"][expert].reshape(1,-1)
        assert torch.equal((dots*s*w).bfloat16(),d["down"][part])
        matrix[part]=dots*w
        off+=n
    assert off==65536 and bool(torch.isfinite(matrix).all())
    return matrix


def reference(d,top):
    from ffn_return import groups,ungroup
    assert top in (10,14)
    src=normalized(d)
    lows,highs,values=[],[],[]
    sat=sub=0
    for i,x in enumerate(src.split(4096)):
        z=groups(x,4,"lane")
        a=z.abs()
        e=a.view(torch.int32)>>23
        denorm=e<127+top-14
        # Independent reference, using exact dyadic steps and ties away.
        step=((e.clamp_min(127+top-14)-5)<<23).view(torch.float32)
        rounded=(a.double()/step.double()+.5).floor().int()
        normal=((e-127-top+15)<<5)+rounded-32
        # The specified FP32 affine transform can round an input near a tie.
        unit=2.**(top-19)
        small=(((a*(.5)+2.**(top-15)).double()-2.**(top-15))*2./unit+.5).floor().int()
        before=torch.where(denorm,small,normal)
        sub+=int(denorm.sum())
        sat+=int((before>511).sum())
        mag=before.clamp_max(511)
        assert int(mag.min())>=0
        bits=mag+(z.view(torch.int32)<0).int()*512
        lows.append(bits.to(torch.uint8).view(-1,2048))
        aa,b,c,h=(bits>>8).unbind(2)
        highs.append((aa+4*b+16*c+64*h).to(torch.uint8))
        exponent=(mag>>5).clamp_min(1)
        mantissa=(mag&31)+((mag>=32).int()<<5)
        absolute=mantissa*((exponent+top-20+127)<<23).view(torch.float32)
        tmp=ungroup(torch.copysign(absolute,z),"lane")
        values.append(tmp*d["scale"].view(-1,1)[4096*i:4096*(i+1)])
    return (torch.cat(lows),torch.cat(highs)),torch.cat(values),dict(
        top=top,saturated=sat,denorm=sub,values=src.numel())
