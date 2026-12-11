"""Reuse a per-row table of signed INT8 exponent weights on XPU3."""

from functools import cache

import torch
import triton
import triton.language as tl

from .kunlun_softmax import _launch_row_peaks


@triton.jit
def _merge_lut_masses(masses, inverse, ROW_TILE: tl.constexpr):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    segment = tl.arange(0, 8)
    partial = tl.load(masses + row[:, None] * 8 + segment[None, :])
    tl.store(inverse + row, 1.0 / tl.sum(partial, axis=1))


@cache
def _lut_kernels():
    from triton.experimental import tle

    from . import kunlun_softmax_lut_payloads as payloads

    @triton.jit
    def build_table(steps, peaks, table, ROWS: tl.constexpr):
        tle.raw.call(payloads.exp_lut_rows, (
            steps, peaks, table, tl.program_id(0), tl.full((), ROWS, tl.int32),
            tl.full((), 64, tl.int32),
        ))

    @triton.jit
    def apply_lut(codes, table, inverse, masses, output, ROWS: tl.constexpr, WRITE: tl.constexpr):
        args = (codes, table, inverse, masses, output, tl.program_id(0), tl.program_id(1),
                tl.full((), ROWS, tl.int32), tl.full((), 64, tl.int32))
        if WRITE:
            tle.raw.call(payloads.lut_probability, args)
        else:
            tle.raw.call(payloads.lut_masses, args)

    return build_table, apply_lut


def softmax_lut(codes, steps, output, rows):
    peaks = torch.empty((rows,), device=codes.device, dtype=torch.float32)
    inverse = torch.empty_like(peaks)
    table = torch.empty((rows, 256), device=codes.device, dtype=torch.float32)
    masses = torch.empty((rows, 8), device=codes.device, dtype=torch.float32)
    build_table, apply_lut = _lut_kernels()
    _launch_row_peaks(codes, steps, peaks, rows)
    build_table[(rows // 64,)](steps, peaks, table, rows, enable_fp_fusion=False)
    grid = (rows // 64, 8)
    table_codes = table.view(torch.int32)
    apply_lut[grid](codes, table_codes, inverse, masses, output, rows, False, enable_fp_fusion=False)
    _merge_lut_masses[(rows // 32,)](masses, inverse, 32, per_op_decision=False)
    apply_lut[grid](codes, table_codes, inverse, masses, output, rows, True, enable_fp_fusion=False)
    return output
