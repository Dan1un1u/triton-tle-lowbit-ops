"""GPU kernels for low-bit Softmax."""

import triton
import triton.language as tl

from .arithmetic import (
    _load_row_tile,
    _nr64_exponent,
    _nr64_probability,
    _nr64_twice_probability,
    _weights,
)


@triton.jit
def _softmax(
    codes_ptr, scales_ptr, lengths_ptr, output_ptr, WIDTH: tl.constexpr, ROW_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    PACKED: tl.constexpr, MASKED: tl.constexpr, ROUND_LOG2: tl.constexpr, LEGACY: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    scale = tl.load(scales_ptr + row) * 1.4426950408889634
    if MASKED:
        length = tl.minimum(tl.load(lengths_ptr + row), WIDTH)
    else:
        length = WIDTH
    columns = tl.arange(0, BLOCK)
    if WIDTH <= BLOCK:
        valid = columns < length
        codes = _load_row_tile(codes_ptr, row, 0, length, ROW_STRIDE, PACKED, BLOCK)
        maximum = tl.max(tl.where(valid, codes, tl.full((), -128, tl.int8)), axis=0).to(tl.int32)
        weight = _weights(codes, maximum, scale, valid, ROUND_LOG2, LEGACY)
        factor = 1.0 / tl.maximum(tl.sum(weight, axis=0), 1.0)
        tl.store(output_ptr + row * OUT_STRIDE + columns, weight * factor, columns < WIDTH)
    else:
        maximum = tl.full((), -128, tl.int32)
        for tile in range(tl.cdiv(WIDTH, BLOCK)):
            indices = tile * BLOCK + columns
            valid = indices < length
            codes = _load_row_tile(codes_ptr, row, tile * BLOCK, length, ROW_STRIDE, PACKED, BLOCK)
            tile_max = tl.max(tl.where(valid, codes, tl.full((), -128, tl.int8)), axis=0).to(tl.int32)
            maximum = tl.maximum(maximum, tile_max)
        total = tl.full((), 0, tl.float32)
        for tile in range(tl.cdiv(WIDTH, BLOCK)):
            indices = tile * BLOCK + columns
            valid = indices < length
            codes = _load_row_tile(codes_ptr, row, tile * BLOCK, length, ROW_STRIDE, PACKED, BLOCK)
            total += tl.sum(_weights(codes, maximum, scale, valid, ROUND_LOG2, LEGACY), axis=0)
        factor = 1.0 / tl.maximum(total, 1.0)
        for tile in range(tl.cdiv(WIDTH, BLOCK)):
            indices = tile * BLOCK + columns
            valid = indices < length
            codes = _load_row_tile(codes_ptr, row, tile * BLOCK, length, ROW_STRIDE, PACKED, BLOCK)
            weight = _weights(codes, maximum, scale, valid, ROUND_LOG2, LEGACY)
            tl.store(output_ptr + row * OUT_STRIDE + indices, weight * factor, indices < WIDTH)


@triton.jit
def _softmax_tiled(
    codes_ptr, scales_ptr, lengths_ptr, output_ptr, stats_ptr,
    WIDTH: tl.constexpr, ROW_STRIDE: tl.constexpr, OUT_STRIDE: tl.constexpr,
    PACKED: tl.constexpr, MASKED: tl.constexpr,
    TILE: tl.constexpr, TILE_COUNT: tl.constexpr, STATS_BLOCK: tl.constexpr, SAVE_STATS: tl.constexpr,
    STATS_STRIDE: tl.constexpr = 1, CACHE_WEIGHTS: tl.constexpr = False,
):
    program = tl.program_id(0)
    row, tile = program // TILE_COUNT, program % TILE_COUNT
    columns = tile * TILE + tl.arange(0, TILE)
    scale = tl.load(scales_ptr + row)
    if not CACHE_WEIGHTS:
        scale *= 1.4426950408889634
    if MASKED:
        length = tl.minimum(tl.load(lengths_ptr + row), WIDTH)
    else:
        length = WIDTH
    valid = columns < length
    if SAVE_STATS or not CACHE_WEIGHTS:
        codes = _load_row_tile(codes_ptr, row, tile * TILE, length, ROW_STRIDE, PACKED, TILE,
                               FULL_TILE=CACHE_WEIGHTS)
    stats = stats_ptr + row * (2 * TILE_COUNT * STATS_STRIDE)
    tile_stat = stats + tile * STATS_STRIDE
    dest = output_ptr + row * OUT_STRIDE + columns

    if SAVE_STATS:
        if CACHE_WEIGHTS:
            maximum = tl.max(codes, axis=0).to(tl.float32)
            local_weights = tl.exp((codes.to(tl.float32) - maximum) * scale)
        else:
            maximum = tl.max(tl.where(valid, codes.to(tl.int32), -128), axis=0)
            local_weights = _weights(codes, maximum, scale, valid, False, False)
        tl.store(tile_stat, maximum.to(tl.float32))
        tl.store(tile_stat + TILE_COUNT * STATS_STRIDE, tl.sum(local_weights, axis=0))
        if CACHE_WEIGHTS:
            tl.store(dest, local_weights)
    else:
        tiles = tl.arange(0, STATS_BLOCK)
        maxima = tl.load(stats + tiles * STATS_STRIDE, tiles < TILE_COUNT, other=-128).to(tl.int32)
        sums = tl.load(stats + (TILE_COUNT + tiles) * STATS_STRIDE, tiles < TILE_COUNT, other=0.0)
        maximum = tl.max(maxima, axis=0)
        if CACHE_WEIGHTS:
            factors = tl.exp((maxima - maximum).to(tl.float32) * scale)
            total = tl.sum(sums * factors, axis=0)
            weights = tl.load(dest).to(tl.float32)
            anchor = tl.exp((tl.load(tile_stat) - maximum.to(tl.float32)) * scale)
            normalized = weights * (anchor / tl.maximum(total, 1.0))
            tl.store(dest, normalized)
        else:
            # Rebase each tile's exponential sum to the global row maximum.
            factors = tl.exp2((maxima - maximum).to(tl.float32) * scale)
            total = tl.sum(sums * factors, axis=0)
            weights = _weights(codes, maximum, scale, valid, False, False)
            normalized = weights / tl.maximum(total, 1.0)
            tl.store(dest, normalized, columns < WIDTH)


@triton.jit
def _log2_softmax_tiled(
    codes_ptr, scales_ptr, lengths_ptr, output_ptr, stats_ptr, seeds_ptr,
    WIDTH: tl.constexpr, ROW_STRIDE: tl.constexpr, OUT_STRIDE: tl.constexpr,
    PACKED: tl.constexpr, MASKED: tl.constexpr,
    LEGACY: tl.constexpr, TILE: tl.constexpr, TILE_COUNT: tl.constexpr, STATS_BLOCK: tl.constexpr,
    STATS_STRIDE: tl.constexpr, PHASE: tl.constexpr, NR64: tl.constexpr,
    ROW_STATS: tl.constexpr = False,
):
    program = tl.program_id(0)
    row, tile = program // TILE_COUNT, program % TILE_COUNT
    columns = tile * TILE + tl.arange(0, TILE)
    if MASKED:
        length = tl.minimum(tl.load(lengths_ptr + row), WIDTH)
    else:
        length = WIDTH
    full_tile: tl.constexpr = ROW_STATS and not PACKED and not MASKED and WIDTH == OUT_STRIDE and WIDTH % TILE == 0
    valid = tl.full((TILE,), True, tl.int1) if full_tile else columns < length
    codes = _load_row_tile(codes_ptr, row, tile * TILE, length, ROW_STRIDE, PACKED, TILE, full_tile)
    stats = stats_ptr + row * (2 * TILE_COUNT * STATS_STRIDE)

    if PHASE == 0:
        maximum = tl.max(tl.where(valid, codes.to(tl.int32), -128), axis=0)
        tl.store(stats + tile * STATS_STRIDE, maximum)
    else:
        tiles = tl.arange(0, STATS_BLOCK)
        if ROW_STATS:
            maximum = tl.load(stats)
        else:
            maxima = tl.load(stats + tiles * STATS_STRIDE, tiles < TILE_COUNT, other=-128).to(tl.int32)
            maximum = tl.max(maxima, axis=0)
        scale = tl.load(scales_ptr + row) * 1.4426950408889634
        # Rounding is relative to the full row maximum in every tile.
        if NR64:
            exponent = _nr64_exponent(codes, maximum, scale)
            # The FP32 exponent field represents 2 ** (15 - exponent) exactly.
            exponent_bits = (142 - exponent) << 23
            int_weight = exponent_bits.to(tl.float32, bitcast=True).to(tl.int32)
            weight = tl.where(valid, int_weight, 0)
        else:
            weight = _weights(codes, maximum, scale, valid, True, LEGACY)
        if PHASE == 1:
            tl.store(stats + (TILE_COUNT + tile) * STATS_STRIDE, tl.sum(weight, axis=0))
        else:
            if not ROW_STATS:
                sums = tl.load(stats + (TILE_COUNT + tiles) * STATS_STRIDE, tiles < TILE_COUNT, other=0)
                total = tl.sum(sums, axis=0)
            if NR64:
                if ROW_STATS:
                    twice = tl.load(stats + STATS_STRIDE)
                else:
                    twice = _nr64_twice_probability(total, seeds_ptr)
                result = tl.where(valid, _nr64_probability(exponent, twice), 0.0)
            else:
                result = weight * (1.0 / tl.maximum(total, 1.0))
            write_width: tl.constexpr = OUT_STRIDE if NR64 else WIDTH
            if full_tile:
                tl.store(output_ptr + row * OUT_STRIDE + columns, result)
            else:
                tl.store(output_ptr + row * OUT_STRIDE + columns, result, columns < write_width)
