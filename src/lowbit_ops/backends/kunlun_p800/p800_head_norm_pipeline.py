"""Connect the native Prefill Q/K Norm row pipeline."""

import triton
import triton.language as tl
from triton.experimental import tle

from . import p800_head_norm_pipeline_entries as raw


@triton.jit
def prefill_head_pipeline(x, gamma, out, ROWS: tl.constexpr, TILE: tl.constexpr, STRIDE: tl.constexpr,
                          HEADS: tl.constexpr, PANEL: tl.constexpr, EPS: tl.constexpr):
    tle.raw.call(raw.prefill_head_prefetch, (
        x, gamma, out, tl.program_id(0), tl.full((), ROWS, tl.int32), tl.full((), TILE, tl.int32),
        tl.full((), STRIDE, tl.int32), tl.full((), HEADS, tl.int32), tl.full((), PANEL, tl.int32),
        tl.full((), EPS, tl.float32),
    ))
