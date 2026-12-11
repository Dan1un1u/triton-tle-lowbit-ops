from functools import cache

import triton
import triton.language as tl
from triton.experimental import tle


@cache
def _kernel():
    import packed_guard_payload

    @triton.jit
    def check(Mass,Forward,Peak,Parts,Minimum:tl.constexpr):
        tle.raw.call(packed_guard_payload.prefill_packed_guard,
                     (Mass,Forward,Peak,Parts,tl.full((),Minimum,tl.float32),tl.program_id(0)))
    return check


@cache
def _merge_kernel():
    import packed_guard_payload

    @triton.jit
    def merge(Parts, Flags):
        tle.raw.call(packed_guard_payload.merge_packed_guard,
                     (Parts, Flags, tl.program_id(0)))
    return merge


def run_packed_guard(mass,forward,peak,parts,flags,minimum):
    _kernel()[(64,)](mass,forward,peak,parts,minimum,enable_fp_fusion=False)
    _merge_kernel()[(64,)](parts,flags,enable_fp_fusion=False)
