"""Compare native contiguous route DMA against the 1D TLE form."""

import torch
import triton
import triton.language as tl
from triton.experimental import tle

from . import p800_decode_combine_entries as native


@triton.jit
def _decode_combine_native(down, weights, output, PANEL: tl.constexpr):
    if PANEL == 64:
        tle.raw.call(native.decode_panel_64, (down, weights, output, tl.program_id(0)))
    else:
        tle.raw.call(native.decode_panel_128, (down, weights, output, tl.program_id(0)))


def native_combine(down, weights, panel):
    output = torch.empty((1, 2048), device=down.device, dtype=down.dtype)
    _decode_combine_native[(8,)](down, weights, output, panel, enable_fp_fusion=False)
    return output
