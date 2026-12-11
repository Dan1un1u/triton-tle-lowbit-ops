"""Load adaptor for FlagTree backends with and without TLE load hints."""

import triton
import triton.language as tl

try:
    from triton.experimental.tle import language
except ImportError:
    language = None


def is_kunlun_backend():
    # The Kunlun driver can expose CUDA as the tensor device and target name.
    return triton.runtime.driver.active.get_current_target.__module__ == "triton.backends.xpu.driver"


if hasattr(language, "load"):
    load = language.load
else:
    @triton.jit
    def load(pointer, mask=None, other=None, is_async: tl.constexpr = False):
        # The hint affects scheduling. A regular load preserves the tensor values.
        return tl.load(pointer, mask=mask, other=other)
