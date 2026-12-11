import triton
import triton.language as tl
from triton.experimental import tle

from . import rmsnorm_mixed_quant_smem_entries as entries


@triton.jit
def mixed_quant_smem_norm(x, r, w, y, z, rstd, q, scale, ROWS: tl.constexpr,
                          TILE: tl.constexpr, EPS: tl.constexpr, RECORD: tl.constexpr):
    tle.raw.call(entries.rmsnorm_mixed_quant_smem, (
        x, r, w, y, z, rstd, q, scale, tl.program_id(0), tl.full((), ROWS, tl.int32),
        tl.full((), TILE, tl.int32), tl.full((), EPS, tl.float32), tl.full((), RECORD, tl.int32),
    ))
