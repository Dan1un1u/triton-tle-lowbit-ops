"""Ascend row-tile launch and kernels from the 1b41186 handoff."""

import triton
import triton.language as tl

from ...ops.swiglu.kernels import _swiglu_codes, _swiglu_round_codes, launch_rows


def select_launcher(preactivation, codes, scale, *, portable):
    rows, columns = preactivation.shape
    aligned = all(t.data_ptr() % 32 == 0 for t in (preactivation, codes, scale))
    if not portable and columns == 768 and rows >= 1024 and aligned:
        return launch_row_tiles
    return None


def launch_portable_rows(preactivation, codes, scale):
    # Preserve the Ascend limit on programs in a single launch.
    launch_rows(preactivation, codes, scale, max_rows=65535)


@triton.jit
def _swiglu_tile_values(Preactivation, row, col, ROWS: tl.constexpr,
                        ROW_TILE: tl.constexpr, ROW_BOUNDARY: tl.constexpr,
                        BLOCK_IO: tl.constexpr):
    if BLOCK_IO:
        gate_tile = tl.make_block_ptr(Preactivation, (ROWS, 384), (768, 1),
                                      (row, col), (ROW_TILE, 128), (1, 0))
        up_tile = tl.make_block_ptr(Preactivation + 384, (ROWS, 384), (768, 1),
                                    (row, col), (ROW_TILE, 128), (1, 0))
        gate = tl.load(gate_tile, boundary_check=ROW_BOUNDARY, padding_option="zero").to(tl.float32)
        up = tl.load(up_tile, boundary_check=ROW_BOUNDARY, padding_option="zero").to(tl.float32)
    else:
        rows = row + tl.arange(0, ROW_TILE)
        columns = col + tl.arange(0, 128)
        offsets = rows[:, None] * 768 + columns[None, :]
        gate = tl.load(Preactivation + offsets, rows[:, None] < ROWS, 0).to(tl.float32)
        up = tl.load(Preactivation + 384 + offsets, rows[:, None] < ROWS, 0).to(tl.float32)
    reciprocal = 1.0 / (1.0 + tl.exp(-gate))
    return ((gate * up) * reciprocal).to(Preactivation.dtype.element_ty)


@triton.jit
def _store_swiglu_tile(Out, value, row, col, ROWS: tl.constexpr, ROW_TILE: tl.constexpr,
                       ROW_BOUNDARY: tl.constexpr, BLOCK_IO: tl.constexpr):
    if BLOCK_IO:
        output = tl.make_block_ptr(Out, (ROWS, 384), (384, 1), (row, col), (ROW_TILE, 128), (1, 0))
        tl.store(output, value, boundary_check=ROW_BOUNDARY)
    else:
        rows = row + tl.arange(0, ROW_TILE)
        columns = col + tl.arange(0, 128)
        tl.store(Out + rows[:, None] * 384 + columns[None, :], value, rows[:, None] < ROWS)


@triton.jit
def _swiglu_384_tile(Preactivation, Out, Scale, row, ROWS: tl.constexpr,
                     ROW_TILE: tl.constexpr, QUANTIZE: tl.constexpr,
                     HALF_MAX: tl.constexpr, ROW_RECIPROCAL: tl.constexpr, BLOCK_IO: tl.constexpr):
    ROW_BOUNDARY: tl.constexpr = () if ROWS % ROW_TILE == 0 else (0,)
    if QUANTIZE:
        v0 = _swiglu_tile_values(Preactivation, row, 0, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        v1 = _swiglu_tile_values(Preactivation, row, 128, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        v2 = _swiglu_tile_values(Preactivation, row, 256, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        if not HALF_MAX:
            v0 = v0.to(tl.float32)
            v1 = v1.to(tl.float32)
            v2 = v2.to(tl.float32)
        max_abs = tl.maximum(tl.abs(v0), tl.maximum(tl.abs(v1), tl.abs(v2)))
        scale = tl.max(max_abs, axis=1).to(tl.float32) * (1.0 / 127.0)
        if ROW_RECIPROCAL:
            inverse = 1.0 / tl.where(scale > 0.0, scale, 1.0)
            c0 = _swiglu_round_codes(v0.to(tl.float32) * inverse[:, None])
            c1 = _swiglu_round_codes(v1.to(tl.float32) * inverse[:, None])
            c2 = _swiglu_round_codes(v2.to(tl.float32) * inverse[:, None])
        else:
            c0 = _swiglu_codes(v0.to(tl.float32), scale[:, None])
            c1 = _swiglu_codes(v1.to(tl.float32), scale[:, None])
            c2 = _swiglu_codes(v2.to(tl.float32), scale[:, None])
        _store_swiglu_tile(Out, c0, row, 0, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        _store_swiglu_tile(Out, c1, row, 128, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        _store_swiglu_tile(Out, c2, row, 256, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        rows = row + tl.arange(0, ROW_TILE)
        tl.store(Scale + rows, scale, rows < ROWS)
    else:
        for tile in tl.static_range(0, 3):
            value = _swiglu_tile_values(Preactivation, row, tile * 128, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
            _store_swiglu_tile(Out, value, row, tile * 128, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)


@triton.jit
def _swiglu_384_block(Preactivation, Out, Scale, ROWS: tl.constexpr, ROW_TILE: tl.constexpr,
                     QUANTIZE: tl.constexpr, HALF_MAX: tl.constexpr = False,
                     ROW_RECIPROCAL: tl.constexpr = False, PERSISTENT: tl.constexpr = False,
                     BLOCK_IO: tl.constexpr = True):
    if PERSISTENT:
        for tile in tl.range(tl.program_id(0), tl.cdiv(ROWS, ROW_TILE), tl.num_programs(0), loop_unroll_factor=1):
            _swiglu_384_tile(Preactivation, Out, Scale, tile * ROW_TILE, ROWS,
                            ROW_TILE, QUANTIZE, HALF_MAX, ROW_RECIPROCAL, BLOCK_IO)
    else:
        _swiglu_384_tile(Preactivation, Out, Scale, tl.program_id(0) * ROW_TILE, ROWS,
                        ROW_TILE, QUANTIZE, HALF_MAX, ROW_RECIPROCAL, BLOCK_IO)



def launch_row_tiles(preactivation, codes, scale):
    rows = preactivation.shape[0]
    row_tile = 32
    rows_per_launch = row_tile * 65535
    for start in range(0, rows, rows_per_launch):
        stop = min(start + rows_per_launch, rows)
        span = stop - start
        blocks = triton.cdiv(span, row_tile)
        persistent = span >= 262144 and span % row_tile == 0
        _swiglu_384_block[(min(blocks, 48) if persistent else blocks,)](
            preactivation[start:stop], codes[start:stop], scale[start:stop],
            span, row_tile, True, True, persistent, persistent, num_warps=4, num_stages=1,
            enable_fp_fusion=False, multibuffer=False,
        )
