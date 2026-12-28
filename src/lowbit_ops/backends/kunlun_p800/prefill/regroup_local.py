"""Bounded LM remap for the short prefix. Source must be a local stable order."""
import torch
import triton
import triton.language as tl
from triton.experimental import tle
import regroup_payload as payload


@triton.jit
def _regroup(Ordered,Steps,Bounds,Index,S,B,P,Work:tl.constexpr):
    tle.raw.call(payload.prefix_regroup,
        (Ordered,Steps,Bounds,Index,S,B,P,tl.program_id(0),tl.full((),Work,tl.int32)))


def regroup(ordered,steps,bounds,work=64):
    assert work in (8,16,32,64,128)
    assert ordered.shape==steps.shape==(262144,) and bounds.shape==(512,512)
    assert ordered.dtype==torch.int32 and steps.dtype==bounds.dtype==torch.float32
    assert all(t.is_contiguous() and t.device==ordered.device for t in (ordered,steps,bounds))
    q=torch.empty_like(ordered)
    step=torch.empty_like(steps)
    pos=torch.empty_like(steps)
    upper=torch.empty_like(bounds)
    _regroup[(512//work,)](ordered,steps,bounds,q,step,upper,pos,work,enable_fp_fusion=False)
    return q,step,upper,pos
