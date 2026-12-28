"""Estimate prefix V range without materializing an 8 MiB absolute value.

Use the same logical 7936 rows as the prefix V reference. No KV page is
changed, and the output contains an integer multiplier for the unit column.
"""

import triton
import triton.language as tl


@triton.jit
def _prefix_partials(V, Peaks, CTX:tl.constexpr):
    pid=tl.program_id(0)
    head=pid//64
    start=(head*CTX+128*(pid%64))*128
    src=tl.load(V+start+tl.arange(0,16384))
    peak=tl.max(tl.abs(src.to(tl.float32)),0)
    tl.store(Peaks+pid,tl.where(pid%64<2,0.,peak))


@triton.jit
def _prefix_codes(Peaks,Gains):
    head=tl.program_id(0)
    x=tl.load(Peaks+head*64+tl.arange(0,64))
    level=tl.maximum(tl.max(x,0),1.e-5)
    step=tl.minimum(127.,tl.maximum(1.,tl.floor(112./level)))
    tl.store(Gains+4+head,step)


def estimate_gains(v,out):
    assert v.shape[0]==4 and v.shape[2]==128 and v.is_contiguous()
    assert v.size(1) in (24576,32768) and out.numel()==8
    scratch=out.new_empty(256)
    _prefix_partials[(256,)](v,scratch,v.size(1),enable_fp_fusion=False)
    _prefix_codes[(4,)](scratch,out,enable_fp_fusion=False)
