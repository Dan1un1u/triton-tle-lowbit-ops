"""Exponent transfer from the independent activation scales to top-k weights.

The Down tensors are in sorted expert order, the top-k factors in token order.
Move the same power of two for both 384-channel halves of a **route**, not
across all eight routes or an entire token.  Keep the INT8 codes untouched.
"""

import torch
import triton
import triton.language as tl


def verify_weight(d):
    """Run once per layer during warmup, never synchronize in the timed path."""
    peak = float(d.abs().max())
    if not 0 <= peak <= 1.0 / 32:
        raise ValueError("FP16 stage needs finite Down weight scale at most 1/32")
    return peak


@triton.jit
def _guard384(S, R, W, SS, WW, FLOOR: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    rid = tl.load(R + i)
    a = tl.load(S + i)
    b = tl.load(S + 32768 + i)
    w = tl.load(W + rid)
    # max(scale) comes from a finite BF16 activation times 1/127. k <=126.
    # After shifting, each half has magnitude < 384*128*128*(1/16)*(1/32)
    # = 12288, so even their sum after BF16 rounding fits comfortably in FP16.
    k = tl.maximum((tl.maximum(a, b).to(tl.int32, bitcast=True) >> 23) - 122, FLOOR)
    div = ((127 - k) << 23).to(tl.float32, bitcast=True)
    gain = ((127 + k) << 23).to(tl.float32, bitcast=True)
    tl.store(SS + i, a * div)
    tl.store(SS + 32768 + i, b * div)
    tl.store(WW + rid, w * gain)


def rescale(args, w, floor=0):
    s, r = args[3], args[5]
    assert floor in (-80, 0)
    assert s.dtype == w.dtype == torch.float32 and s.numel() == 65536
    assert s.is_contiguous() and r.is_contiguous() and r.numel() == 32768
    ss, ww = torch.empty_like(s), torch.empty_like(w)
    _guard384[(128,)](s, r, w, ss, ww, floor, num_warps=2, enable_fp_fusion=False)
    return (*args[:3], ss, *args[4:]), ww
