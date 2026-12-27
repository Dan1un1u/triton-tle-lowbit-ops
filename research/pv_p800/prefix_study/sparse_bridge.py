"""Compile the selected probe bridge via FlagTree's XPU3 TLE handler."""
import triton
import triton.language as tl
from triton.experimental import tle
import sparse_bridge_payload as payload


@triton.jit
def live_bridge(scores,qs,ks,vs,counts,ready,peaks,TILE:tl.constexpr,
                SCALE:tl.constexpr,STRIDE:tl.constexpr,PRE:tl.constexpr,MAPPED:tl.constexpr=False):
    args=(scores,qs,ks,vs,counts,ready,peaks,peaks,tl.program_id(0),
          tl.full((),TILE,tl.int32),tl.full((),SCALE,tl.float32),tl.full((),STRIDE,tl.int32))
    if MAPPED:
        tle.raw.call(payload.bridge_live_mapped,args)
    elif PRE:
        tle.raw.call(payload.bridge_live_first,args)
    else:
        tle.raw.call(payload.bridge_live_sparse,args)
