"""Experimental causal exponent budgeting for the sealed R44 PV kernels.

The protected first page does not feed the FP8 multiplier. Keep estimating
the mean from 256:8192 to avoid prefix outliers. Cover every consumed
prefix row in the range check, leave one magnitude bit of headroom and
change only the binary exponent. Do not infer guarantees about future pages.
"""
import torch
import triton
import triton.language as tl
if __package__:
    from .runtime import Workspace
else:
    from runtime import Workspace


@triton.jit
def _extended(V, VS, TABLE, PART, VSTR: tl.constexpr, SSTR: tl.constexpr):
    i = tl.program_id(0) // 4
    h = tl.program_id(0) % 4
    col = tl.program_id(1)*32 + tl.arange(0,32)
    token = tl.arange(0,64)
    # Same first 124 reductions as R44. Store pages 1,2,3 in slots 124..126.
    page = tl.where(i < 124,i+4,i-123)
    src = tl.load(TABLE+page)
    raw = tl.load(V+src*VSTR+h*8192+col[:,None]*64+token[None,:])
    scale = tl.load(VS+src*SSTR+4*token+h)
    v = raw.to(tl.float32)*scale[None,:]
    off = (h*128 + col)*128+i
    tl.store(PART+off,tl.sum(v,1))
    tl.store(PART+65536+off,tl.max(tl.abs(v),1))


@triton.jit
def _budget(PART, OUT, Z: tl.constexpr, LIMIT: tl.constexpr):
    ch = tl.program_id(0)
    i = tl.arange(0,128)
    x = tl.load(PART+ch*128+i, i < 124, 0.)
    a = tl.load(PART+65536+ch*128+i, i < 127, 0.)
    m = tl.sum(x,0)*(1./7936.)
    if Z:
        m = 0. * m
    peak = tl.max(tl.where(i<124,a,0.),0)
    base = tl.maximum(peak,1.e-5)*(1./254.)
    envelope = tl.max(a,0)+tl.abs(m)
    ratio = tl.maximum(1.,envelope/(base*LIMIT))
    # Next power of two, leaving exact powers unchanged. All ratios >= 1.
    mul = ((ratio.to(tl.int32,bitcast=True)+0x007fffff)&0x7f800000).to(tl.float32,bitcast=True)
    tl.store(OUT+ch,m)
    tl.store(OUT+512+ch,base*mul)


class Budget(Workspace):
    zero = False
    limit = 224.

    def calibrate(self):
        assert self.e4 and self.epi and self.prefix==1 and self.suffix==0
        assert self.limit in (112.,224.,448.)
        v = self.v
        self.scratch = torch.empty((2,512,128),device=v.codes.device,dtype=torch.float32)
        _extended[(4*127,4)](v.codes,v.scales,self.table,self.scratch,
                             v.codes.stride(0),v.scales.stride(0),num_warps=4)
        _budget[(512,)](self.scratch,self.meta,self.zero,self.limit,num_warps=1)
