from functools import cache

import triton
import triton.language as tl
from triton.experimental import tle


@cache
def _kernel():
    import vector_guard_payload

    @triton.jit
    def check(Mass,Forward,Peak,Parts,Minimum:tl.constexpr):
        tle.raw.call(vector_guard_payload.prefill_vector_guard,
                     (Mass,Forward,Peak,Parts,tl.full((),Minimum,tl.float32),tl.program_id(0)))
    return check


@cache
def _merge_kernel():
    import vector_guard_payload

    @triton.jit
    def merge(Parts, Flags):
        tle.raw.call(vector_guard_payload.merge_vector_guard,
                     (Parts, Flags, tl.program_id(0)))
    return merge


def run_vector_guard(mass,forward,peak,parts,flags,minimum):
    _kernel()[(64,)](mass,forward,peak,parts,minimum,enable_fp_fusion=False)
    _merge_kernel()[(64,)](parts,flags,enable_fp_fusion=False)


@cache
def _head_kernel():
    import vector_guard_payload

    @triton.jit
    def check(Mass,Forward,Peak,Flags,Minimum:tl.constexpr):
        tle.raw.call(vector_guard_payload.prefill_head_guard,
                     (Mass,Forward,Peak,Flags,tl.full((),Minimum,tl.float32),tl.program_id(0)))
    return check


def run_head_guard(mass,forward,peak,flags,minimum):
    assert minimum > 0 and forward.element_size()==8
    _head_kernel()[(64,)](mass,forward,peak,flags,minimum,enable_fp_fusion=False)
