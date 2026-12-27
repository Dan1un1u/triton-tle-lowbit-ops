"""Diagnose BF16-dependent quantization. Mathematical and physical granularity are separate."""
import torch
import triton
import triton.language as tl
from portable.swiglu import _swiglu_codes


def make_table(dev):
    # Positive normal BF16 values. Division by a shared power of two cancels.
    a=torch.arange(128,device=dev,dtype=torch.int32)[:,None]+(127<<7)
    b=a-torch.arange(1024,device=dev,dtype=torch.int32)[None,:]
    def fp(v):
        return (v<<16).view(torch.float32)
    return (fp(b)/(fp(a)*(1.0/127.))).round().clamp(0,127).to(torch.int8)


@triton.jit
def _discrete(peak,MODE:tl.constexpr):
    if MODE==0 or MODE==6 or MODE==7:
        return peak*(1./127.)
    elif MODE==1:
        s=peak*(1./127.)
        return ((s.to(tl.uint32,bitcast=True)+0x7fffff)&0x7f800000).to(tl.float32,bitcast=True)
    elif MODE==2:
        s=peak*(1./127.)
        return ((s.to(tl.uint32,bitcast=True)+0x400000)&0x7f800000).to(tl.float32,bitcast=True)
    elif MODE==3:
        return (peak*(1./127.)).to(tl.bfloat16).to(tl.float32)
    elif MODE==4:
        return peak*(1./128.)
    else:
        s=peak*(1./127.)
        return ((s.to(tl.uint32,bitcast=True)+0x4000)&0x7fff8000).to(tl.float32,bitcast=True)


@triton.jit
def _encode(y,peak,scale,LUT,MODE:tl.constexpr):
    if MODE==6:
        mag=(tl.abs(y).to(tl.uint32,bitcast=True)>>16).to(tl.int32)
        v=(peak.to(tl.uint32,bitcast=True)>>16).to(tl.int32)
        diff=v-mag
        ix=(v&127)*1024+diff
        code=tl.load(LUT+ix,(diff<1024)&(v!=0),0).to(tl.int32)
        return tl.where(y<0,-code,code).to(tl.int8)
    elif MODE==1 or MODE==2 or MODE==7:
        ratio=y*(1./tl.where(scale>0,scale,1.))
        t=tl.minimum(127.,tl.maximum(-127.,ratio))
        return ((t+12582912.).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)
    else:
        return _swiglu_codes(y,scale)


@triton.jit
def _row_quant(Z,Scale,Y,LUT,MODE:tl.constexpr,BM:tl.constexpr):
    row=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.arange(0,128)
    p=row[:,None]*384+n[None,:]
    a=tl.load(Z+p).to(tl.float32)
    b=tl.load(Z+p+128).to(tl.float32)
    c=tl.load(Z+p+256).to(tl.float32)
    peak=tl.max(tl.maximum(tl.abs(a),tl.maximum(tl.abs(b),tl.abs(c))),1)
    s=_discrete(peak,MODE)
    tl.store(Scale+row,s)
    tl.store(Y+p,_encode(a,peak[:,None],s[:,None],LUT,MODE))
    tl.store(Y+p+128,_encode(b,peak[:,None],s[:,None],LUT,MODE))
    tl.store(Y+p+256,_encode(c,peak[:,None],s[:,None],LUT,MODE))


@triton.jit
def _silu_lut(Q):
    # Sign/exponent/mantissa indexing preserves the value before up multiplication.
    i=tl.program_id(0)*256+tl.arange(0,256)
    x=i.to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)
    tl.store(Q+i,x*tl.sigmoid(x))


@triton.jit
def _eval(X,Y,Q,LUT:tl.constexpr):
    r=tl.program_id(0)//3
    col=(tl.program_id(0)%3)*128+tl.arange(0,128)
    g=tl.load(X+r*768+col)
    u=tl.load(X+r*768+col+384).to(tl.float32)
    if LUT:
        z=tl.load(Q+g.to(tl.uint16,bitcast=True).to(tl.int32))
    else:
        t=g.to(tl.float32)
        z=t*tl.sigmoid(t)
    tl.store(Y+r*384+col,z*u)


def sigmoid_table(dev):
    r=torch.empty(65536,device=dev,dtype=torch.float32)
    _silu_lut[(256,)](r,num_warps=1,enable_fp_fusion=False)
    return r


def apply(g,t,lookup):
    z=torch.empty((65536,384),device=g.device,dtype=g.dtype)
    _eval[(65536*3,)](g,z,t,lookup,num_warps=1,enable_fp_fusion=False)
    return z


def quant(z,lut,mode,bm=2):
    y=torch.empty_like(z,dtype=torch.int8)
    s=torch.empty(len(z),device=z.device,dtype=torch.float32)
    _row_quant[(len(z)//bm,)](z,s,y,lut,mode,bm,num_warps=bm,enable_fp_fusion=False)
    return y,s


def torch_ref(z,mode):
    peak=z.float().abs().amax(1)
    s=peak*(1./127.)
    if mode in (1,2):
        # Rebuild the exponent from float32 bits. Mode 2 rounds the mantissa
        # at 1.5, the arithmetic mid-point of adjacent powers of two.
        off=0x7fffff if mode==1 else 0x400000
        s=((s.view(torch.int32)+off)&0x7f800000).view(torch.float32)
    if mode==3:
        s=s.bfloat16().float()
    if mode==4:
        s=peak*(1./128.)
    if mode==5:
        s=((s.view(torch.int32)+0x4000)&0x7fff8000).view(torch.float32)
    den=s[:,None].masked_fill(s[:,None]<=0,1.)
    ratio=z*den.reciprocal() if mode==7 else z/den
    return ratio.round().clamp(-127,127).to(torch.int8),s
