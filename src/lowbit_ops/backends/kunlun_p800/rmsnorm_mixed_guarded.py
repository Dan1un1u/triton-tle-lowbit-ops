import triton
import triton.language as tl
from triton.experimental import tle

from . import rmsnorm_mixed_guarded_entries as entries
from . import rmsnorm_residual_lm_entries as residual_lm
from . import rmsnorm_sram_codes_entries as sram_codes


@triton.jit
def mixed_guarded_norm(x, r, w, y, z, rstd, q, scale, ROWS: tl.constexpr, TILE: tl.constexpr,
                       EPS: tl.constexpr, RECORD: tl.constexpr):
    tle.raw.call(entries.p800_add_norm_quant_guarded, (
        x, r, w, y, z, rstd, q, scale, tl.program_id(0), tl.full((), ROWS, tl.int32),
        tl.full((), TILE, tl.int32), tl.full((), EPS, tl.float32), tl.full((), RECORD, tl.int32),
    ))


@triton.jit
def lm_scheduled_norm(x, r, w, y, z, rstd, q, scale, ROWS: tl.constexpr, TILE: tl.constexpr,
                      EPS: tl.constexpr, RECORD: tl.constexpr):
    tle.raw.call(residual_lm.p800_add_norm_quant_residual_lm, (
        x, r, w, y, z, rstd, q, scale, tl.program_id(0), tl.full((), ROWS, tl.int32),
        tl.full((), TILE, tl.int32), tl.full((), EPS, tl.float32), tl.full((), RECORD, tl.int32),
    ))


@triton.jit
def sram_code_scheduled_norm(x, r, w, y, z, rstd, q, scale, ROWS: tl.constexpr,
                             TILE: tl.constexpr, EPS: tl.constexpr, RECORD: tl.constexpr):
    tle.raw.call(sram_codes.p800_norm_encode_to_shared, (
        x, r, w, y, z, rstd, q, scale, tl.program_id(0), tl.full((), ROWS, tl.int32),
        tl.full((), TILE, tl.int32), tl.full((), EPS, tl.float32), tl.full((), RECORD, tl.int32),
    ))
