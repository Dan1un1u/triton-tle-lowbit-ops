"""M177. A 12-bit BF16 message relative to the *existing* activation exponent.

Only the wire between INT8 Down and the routed sum changes. No tile or
channel reduction. This diagnostic is restricted to a checked dynamic
range. The restrictions are sufficient conditions, not model heuristics.
"""
import math
import torch
import triton
import triton.language as tl


def bounds(d):
    # (-16 .. +14) relative exponent covers 31 nonzero bins. 0 is special.
    assert d["dw"].dtype==torch.int8 and d["mid"].dtype==torch.int8
    assert d["dws"].dtype==d["scale"].dtype==torch.float32
    assert d["mid"].shape==(65536,768) and d["scale"].numel()==65536
    assert int(d["mid"].min())>=-127
    step=d["scale"].view(-1)
    assert bool((step>=0).all()) and bool(torch.isfinite(step).all())
    # Restrict to normal values with ample room for FP32 and BF16.
    assert bool(((step==0)|((step>=2.**-64)&(step<2.**64))).all())
    ws=d["dws"].abs().reshape(128,2048)
    assert bool(torch.isfinite(ws).all())
    lo=.99*float(torch.where(ws>0,ws,torch.inf).amin())
    sums=d["dw"].to(torch.int32).abs().sum(-1,dtype=torch.int32)
    assert int(sums.max())<=128*768
    hi=1.01*127*float((sums.double()*ws.double()).max())
    low=math.floor(math.log2(lo))
    high=math.ceil(math.log2(hi))
    assert low>=-16 and high<=14,(low,high)
    return dict(low=low,high=high,minimum_relative=lo,upper_relative=hi,
                scale_min=float(step.min()),scale_max=float(step.max()))


@triton.jit
def _publish(Y,H,z,S,row,first,valid,M:tl.constexpr,N:tl.constexpr,RNE:tl.constexpr):
    raw=z.to(tl.uint16,bitcast=True).to(tl.int32)
    exp=S.to(tl.int32,bitcast=True)>>23
    bias=(tl.maximum(exp,17)-17)<<7
    delta=tl.maximum((raw&32767)-bias[:,None],0)
    if RNE:
        code=tl.minimum((delta+((delta>>1)&1))>>1,2047)
    else:
        code=delta>>1
    words=code|((raw>>4)&2048)
    # Four MMAC columns at stride 4 occupy one lane. Emit 4 low bytes
    # and 4 high nibbles, contracting the latter in that lane only.
    a=tl.trans(tl.reshape(words,(M,N//16,4,4)),(0,1,3,2))
    s02,s13=tl.split(tl.reshape(a,(M,N//4,2,2)))
    x,w=tl.split(s02)
    y,v=tl.split(s13)
    data=(x&255)|((y&255)<<8)|((w&255)<<16)|((v&255)<<24)
    high=(x>>8)|((y>>8)<<4)|((w>>8)<<8)|((v>>8)<<12)
    slot=row[:,None]*512+first//4+tl.arange(0,N//4)[None,:]
    tl.store(Y.to(tl.pointer_type(tl.int32))+slot,data,valid[:,None])
    tl.store(H+slot,high.to(tl.int16),valid[:,None])


@triton.jit
def _consume(q,H,Step,row,col):
    exp=tl.load(Step+row).to(tl.int32,bitcast=True)>>23
    # The restored result is BF16, then widened exactly to FP32.
    h=tl.load(H+row*512+col//4).to(tl.int32)
    word=q.to(tl.int32)|(((h>>((col&3)*4))&15)<<8)
    mag=word&2047
    raw=tl.where(mag!=0,(mag<<1)+((exp-17)<<7),0)
    return (raw|((word&2048)<<4)).to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)


def reference(d,rne):
    v=d["down"].view(torch.int16).int()&65535
    magnitude=v%32768
    exp=(d["scale"].view(torch.int32).reshape(-1,1)>>23)
    bias=(exp.clamp_min(17)-17)*128
    delta=magnitude-bias
    assert bool(((magnitude==0)|((delta>=128)&(delta<4096))).all())
    code=delta.clamp_min(0)//2
    if rne:
        code=(code+((delta%2)*(code%2))).clamp_max(2047)
    sign=v//32768
    bits=code+sign*2048
    logical=torch.where(code==0,0,code*2+bias)+sign*32768
    restored=logical.to(torch.int16).view(torch.bfloat16)
    # This checks each value, unlike a block-norm summary.
    assert bool(((restored.float()-d["down"].float()).abs()*129<=d["down"].float().abs()).all())
    q=bits.reshape(-1,4,4).transpose(1,2).reshape(65536,2048)
    headers=(q//256).view(-1,4)
    a,b,c,z=headers.unbind(1)
    packed=(a+16*b+256*c+4096*z).to(torch.int16).view(65536,512)
    return (q.to(torch.uint8),packed),restored
