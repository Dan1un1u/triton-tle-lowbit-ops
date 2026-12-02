"""Two-launch fixed-point RMS front end for the fusion control."""

import triton
import triton.language as tl

from irq_rsqrt import reciprocal_rms_q16
from kernels import _load_residual, _u8_code


@triton.jit
def _pack_a8(X, InputI8, sx, zx):
    base = tl.program_id(0) * 3072
    x0 = _load_residual(X + base, 0, 2048)
    x1 = _load_residual(X + base, 2048, 1024)
    inverse_scale = 1.0 / sx
    code0 = _u8_code(x0 * inverse_scale + zx)
    code1 = _u8_code(x1 * inverse_scale + zx)
    tl.store(InputI8 + base + tl.arange(0, 2048), (code0 - 128).to(tl.int8))
    tl.store(InputI8 + base + 2048 + tl.arange(0, 1024), (code1 - 128).to(tl.int8))


@triton.jit
def _reduce_a8(InputI8, S, Rho, Lut, zx, eps_q8):
    row = tl.program_id(0)
    base = row * 3072
    signed0 = tl.load(InputI8 + base + tl.arange(0, 2048)).to(tl.int32)
    signed1 = tl.load(InputI8 + base + 2048 + tl.arange(0, 1024)).to(tl.int32)
    centered0 = (signed0 + 128) - zx
    centered1 = (signed1 + 128) - zx
    summed = tl.sum(centered0 * centered0, axis=0) + tl.sum(centered1 * centered1, axis=0)
    tl.store(S + row, summed)
    rho = reciprocal_rms_q16(summed, eps_q8, Lut)
    tl.store(Rho + row, rho)


def launch_unfused_input(x, signed_input, square_sum, rho_q16, lut, sx, zx, eps_q8, rows):
    """Write signed A8, then reread it to produce the integer RMS statistics."""
    grid = (rows,)
    _pack_a8[grid](x, signed_input, sx, zx, enable_fp_fusion=False)
    _reduce_a8[grid](signed_input, square_sum, rho_q16, lut, zx, eps_q8, enable_fp_fusion=False)
