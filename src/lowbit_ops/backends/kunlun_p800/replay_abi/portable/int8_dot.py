"""Integer dot tiles and accumulator handling for the Kunlun XPU backend."""

import os

import triton
import triton.language as tl


@triton.jit
def expanded_int8_dot(a, b, acc=None):
    # All signed INT8 values fit in BF16. With this K bound even the
    # largest partial integer sum fits exactly in FP32.
    tl.static_assert(a.shape[1] <= 1024)
    return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)


@triton.jit
def restore_kunlun_int8_units(value):
    """Recover signed-code units from the normalized XPU3 SDNN result."""
    return value.to(tl.float32) * 160000.0


def use_kunlun_native_int8():
    return (
        os.environ.get("FLAGOS_P800_INT8_SDNN") == "1"
        and os.environ.get("XMLIR_MATMUL_FAST_MODE", "0") == "0"
        and triton.runtime.driver.active.get_current_target().arch == 3
    )
