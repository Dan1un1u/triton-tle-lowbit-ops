"""P800 specialization of the shared signed INT8 row Softmax."""

from functools import cache

import torch
import triton
import triton.language as tl


@triton.jit
def _row_peaks(codes, steps, peaks, width: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, tile)
    step = tl.load(steps + row)
    maximum = tl.full((tile,), float("-inf"), tl.float32)
    for block in tl.static_range(width // tile):
        logits = tl.load(codes + row * width + block * tile + lane).to(tl.float32)
        maximum = tl.maximum(maximum, logits * step)
    tl.store(peaks + row, tl.max(maximum, 0))


@triton.jit
def _softmax_tile(codes, steps, peaks, masses, inverse, output,
                  rows: tl.constexpr, width: tl.constexpr, block_m: tl.constexpr,
                  block_n: tl.constexpr, sum_only: tl.constexpr):
    row_block, column_block = tl.program_id(0), tl.program_id(1)
    row_start = row_block * block_m
    column_start = column_block * block_n
    row = row_start + tl.arange(0, block_m)
    src = tl.make_block_ptr(codes, (rows, width), (width, 1), (row_start, column_start),
                            (block_m, block_n), (1, 0))
    logits = tl.load(src).to(tl.float32)
    step = tl.load(steps + row)
    peak = tl.load(peaks + row)
    weights = tl.exp(logits * step[:, None] - peak[:, None])
    if sum_only:
        # The narrow SDNN matrix product performs the reduction across columns.
        # The accumulator returns sixteen identical columns for this tile.
        ones = tl.full((block_n, 16), 1.0, tl.bfloat16)
        total = tl.dot(weights.to(tl.bfloat16), ones, out_dtype=tl.float32)
        index = (row * (width // block_n) + column_block) * 16
        tl.store(masses + index[:, None] + tl.arange(0, 16)[None, :], total)
    else:
        inv = tl.load(inverse + row)
        dst = tl.make_block_ptr(output, (rows, width), (width, 1), (row_start, column_start),
                               (block_m, block_n), (1, 0))
        tl.store(dst, (weights * inv[:, None]).to(output.dtype.element_ty))


@triton.jit
def _merge_masses(masses, inverse, tiles: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.arange(0, tiles)
    partial = tl.load(masses + (row * tiles + tile) * 16)
    tl.store(inverse + row, 1.0 / tl.sum(partial, 0))


@cache
def _native_row_peak():
    from triton.experimental import tle

    from . import kunlun_softmax_peak_payload

    @triton.jit
    def launch(codes, steps, peaks, ROWS: tl.constexpr, TILE: tl.constexpr):
        tle.raw.call(kunlun_softmax_peak_payload.int8_softmax_row_peak, (
            codes, steps, peaks, tl.program_id(0), tl.full((), ROWS, tl.int32), tl.full((), TILE, tl.int32),
        ))

    return launch


def _launch_row_peaks(codes, steps, peaks, rows):
    from backends.kunlun_p800.raw_prefill import raw_prefill_available

    if (codes.is_contiguous() and steps.is_contiguous() and codes.data_ptr() % 64 == 0
            and raw_prefill_available()):
        tile = 64
        _native_row_peak()[(triton.cdiv(rows, tile),)](codes, steps, peaks, rows, tile)
    else:
        _row_peaks[(rows,)](codes, steps, peaks, 32768, 8192, per_op_decision=False)


def _softmax_int8_32k_tiles(codes, steps, output, rows):
    """Apply stable Softmax to 32K columns in complete 16-row tiles."""
    width, block_m, block_n = 32768, 16, 4096
    tiles = width // block_n
    peaks = torch.empty((rows,), device=codes.device, dtype=torch.float32)
    inverse = torch.empty_like(peaks)
    masses = torch.empty((rows, tiles, 16), device=codes.device, dtype=torch.float32)

    _launch_row_peaks(codes, steps, peaks, rows)
    grid = (rows // block_m, tiles)
    args = (codes, steps, peaks, masses, inverse, output, rows, width, block_m, block_n)
    _softmax_tile[grid](*args, True, exp_range="-72:0", is_sdnn=True,
                        isCloseMemoryAsync=True, num_stages=1)
    _merge_masses[(rows,)](masses, inverse, tiles, per_op_decision=False)
    _softmax_tile[grid](*args, False, exp_range="-72:0", is_sdnn=True,
                        isCloseMemoryAsync=True, num_stages=1)
    return output



def softmax_int8_32k(codes, steps, output, rows):
    """Use a row exponent table for aligned full-length BF16 output."""
    if (output.dtype == torch.bfloat16 and rows % 64 == 0 and rows < 65536
            and codes.is_contiguous() and steps.is_contiguous() and output.is_contiguous()
            and codes.data_ptr() % 64 == output.data_ptr() % 64 == 0):
        from backends.kunlun_p800.raw_prefill import raw_prefill_available

        if raw_prefill_available():
            from .kunlun_softmax_lut import softmax_lut

            return softmax_lut(codes, steps, output, rows)
    return _softmax_int8_32k_tiles(codes, steps, output, rows)
