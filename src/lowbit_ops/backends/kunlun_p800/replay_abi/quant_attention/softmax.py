"""Softmax for rows of packed INT4 or signed INT8 logits."""

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

from portable import triton_load as tle

try:
    from triton.language.extra.cann.extension import extract_slice as _extract_npu_slice
except ImportError:
    _extract_npu_slice = None

from .kernel_utils import load_codes, unpack_int4_bytes
from .tensors import QuantizedRows, validate_lengths


@lru_cache(maxsize=16)
def _nr64_seeds(device: torch.device) -> torch.Tensor:
    # Q30 reciprocals of the midpoints of 64 equal intervals over [1, 2).
    midpoints = range(129, 256, 2)
    rounded = [((1 << 38) + midpoint) // (2 * midpoint) for midpoint in midpoints]
    return torch.tensor(rounded, dtype=torch.int64, device=device)


@lru_cache(maxsize=16)
def _supports_resident_softmax(device: torch.device) -> bool:
    return torch.npu.get_device_name(device) == "Ascend910_9382"


@triton.jit
def _rounded_exponent(distance, LEGACY: tl.constexpr):
    limit: tl.constexpr = 15.0 if LEGACY else 127.0
    return tl.minimum(distance + 0.5, limit).to(tl.int32)


@triton.jit
def _nr64_exponent(codes, maximum, scale):
    distance = tl.maximum(maximum - codes.to(tl.int32), 0).to(tl.float32) * scale
    return _rounded_exponent(distance, True)


@triton.jit
def _nr64_probability(exponent, twice):
    weight = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    # With twice <= 510, this implements the legacy half-up rounding exactly.
    code = (twice.to(tl.float32) * weight * 0.5 + 0.5).to(tl.int32)
    return code.to(tl.float32) * (1.0 / 255.0)


@triton.jit
def _nr64_twice_probability(total, seeds_ptr):
    total = tl.maximum(total, 1).to(tl.int64)
    rounded_leading = (total.to(tl.float32).to(tl.int32, bitcast=True) >> 23) - 127
    # Casting to FP32 can round an integer just below a power of two upward.
    power = tl.full((), 1, tl.int64) << rounded_leading
    leading = rounded_leading - (total < power).to(tl.int32)
    normalized = total << (30 - leading)
    seed = tl.load(seeds_ptr + ((normalized - (1 << 30)) >> 24))
    reciprocal = (seed * ((2 << 30) - ((normalized * seed) >> 30))) >> 30
    return ((255 * reciprocal) >> (leading + 14)).to(tl.int32)


@triton.jit
def _nr64_tile_codes(codes, row_codes, start, columns, TILE: tl.constexpr, REUSE_CODES: tl.constexpr):
    if REUSE_CODES:
        return _extract_npu_slice(codes, [start], [TILE], [1])
    return tle.load(row_codes + start + columns, is_async=False)


@triton.jit
def _nr64_resident_twice(
    codes, weights, seeds_ptr, usable,
    BYTE_WIDTH: tl.constexpr, TILE: tl.constexpr, PACKED: tl.constexpr,
):
    CODES_PER_BYTE: tl.constexpr = 2 if PACKED else 1
    TILES: tl.constexpr = BYTE_WIDTH // TILE

    # For a nonnegative finite scale every unseen weight contributes at least one.
    # With a total of 2**24 or higher the Q30 Newton reciprocal gives UINT8 zero
    # even for the largest weight (2**15).
    tile = tl.full((), 0, tl.int32)
    total = tl.full((), 0, tl.int32)
    lower_bound = tl.full((), BYTE_WIDTH * CODES_PER_BYTE, tl.int32)
    while (tile < TILES) & (~usable | (lower_bound < (1 << 24))):
        block = _extract_npu_slice(codes, [tile * TILE], [TILE], [1]).to(tl.int32)
        if PACKED:
            gathered = tl.gather(weights, block, axis=0).to(tl.int32, bitcast=True)
        else:
            gathered = tl.gather(weights, block + 128, axis=0).to(tl.int32)
        total += tl.sum(gathered, axis=0)
        tile += 1
        lower_bound = total + (TILES - tile) * (TILE * CODES_PER_BYTE)

    if tile < TILES:
        twice = tl.full((), 0, tl.int32)
    else:
        twice = _nr64_twice_probability(total, seeds_ptr)
    return twice


@triton.jit
def _nr64_fused_row(codes_ptr, scales_ptr, seeds_ptr, output_ptr,
                    WIDTH: tl.constexpr, TILE: tl.constexpr, REUSE_CODES: tl.constexpr = False):
    row = tl.program_id(0)
    row_codes = codes_ptr + row * WIDTH
    codes = tle.load(row_codes + tl.arange(0, WIDTH), is_async=False)
    maximum = tl.max(codes, axis=0).to(tl.int32)
    scale = tl.load(scales_ptr + row) * 1.4426950408889634
    # Every column uses the same row maximum and scale. Evaluate the legacy
    # exponent once for each possible INT8 code, even when codes are repeated.
    exponents = _nr64_exponent(tl.arange(0, 256) - 128, maximum, scale)
    weights = ((142 - exponents) << 23).to(tl.float32, bitcast=True)
    columns = tl.arange(0, TILE)
    usable = (scale >= 0.0) & (scale < float("inf"))
    if REUSE_CODES:
        twice = _nr64_resident_twice(codes, weights, seeds_ptr, usable, WIDTH, TILE, False)
    else:
        total = tl.full((), 0, tl.int32)
        for tile in range(WIDTH // TILE):
            block = _nr64_tile_codes(codes, row_codes, tile * TILE, columns, TILE, False)
            weight = tl.gather(weights, block.to(tl.int32) + 128, axis=0)
            total += tl.sum(weight.to(tl.int32), axis=0)
        twice = _nr64_twice_probability(total, seeds_ptr)
    probability = _nr64_probability(exponents, twice).to(tl.float16)
    zero_row = usable & (twice == 0)
    for tile in range(WIDTH // TILE):
        offsets = tile * TILE + columns
        if zero_row:
            values = tl.full((TILE,), 0, tl.float16)
        else:
            block = _nr64_tile_codes(codes, row_codes, tile * TILE, columns, TILE, REUSE_CODES)
            values = tl.gather(probability, block.to(tl.int32) + 128, axis=0)
        tl.store(output_ptr + row * WIDTH + offsets, values)


@triton.jit
def _nr64_packed_tile_sum(packed, table, unit_tile, OFFSET: tl.constexpr, TILE: tl.constexpr):
    if unit_tile:
        result = tl.full((), TILE * 2, tl.float32)
    else:
        block = _extract_npu_slice(packed, [OFFSET], [TILE], [1]).to(tl.int32)
        result = tl.sum(tl.gather(table, block, axis=0), axis=0)
    return result


@triton.jit
def _nr64_packed_row(codes_ptr, scales_ptr, seeds_ptr, out_words,
                     BYTE_WIDTH: tl.constexpr, TILE: tl.constexpr):
    tl.static_assert(BYTE_WIDTH == 2 * TILE)
    row = tl.program_id(0)
    packed = tle.load(codes_ptr + row * BYTE_WIDTH + tl.arange(0, BYTE_WIDTH), is_async=False)
    columns = tl.arange(0, TILE)
    # Bias both INT4 nibbles. Each signed 16-bit lane holds two biased codes.
    biased = packed.to(tl.int16) ^ 136
    peaks = tl.maximum(biased & 15, biased >> 4)
    peak_first = tl.max(_extract_npu_slice(peaks, [0], [TILE], [1]), axis=0).to(tl.int32) - 8
    peak_second = tl.max(_extract_npu_slice(peaks, [TILE], [TILE], [1]), axis=0).to(tl.int32) - 8
    maximum = tl.maximum(peak_first, peak_second)
    scale = tl.load(scales_ptr + row) * 1.4426950408889634
    usable = (scale >= 0.0) & (scale < float("inf"))
    clipped = usable & (_nr64_exponent(tl.minimum(peak_first, peak_second), maximum, scale) == 15)
    first_unit = clipped & (peak_first < peak_second)
    second_unit = clipped & (peak_second < peak_first)
    all_bytes = tl.arange(0, 256)
    low = ((all_bytes & 15) ^ 8) - 8
    high = ((all_bytes >> 4) ^ 8) - 8
    low_exp = _nr64_exponent(low, maximum, scale)
    high_exp = _nr64_exponent(high, maximum, scale)
    low_weight = ((142 - low_exp) << 23).to(tl.float32, bitcast=True).to(tl.int32)
    high_weight = ((142 - high_exp) << 23).to(tl.float32, bitcast=True).to(tl.int32)
    pair_weight = low_weight + high_weight
    if usable:
        # A pair contains at most 2**16 and each unseen pair contributes at least two.
        # Below 2**24 the FP32 sum is exact. At the cutoff every probability code is zero.
        table = pair_weight.to(tl.float32)
        total = _nr64_packed_tile_sum(packed, table, first_unit, 0, TILE)
        if total + TILE * 2 >= 16777216.0:
            twice = tl.full((), 0, tl.int32)
        else:
            total += _nr64_packed_tile_sum(packed, table, second_unit, TILE, TILE)
            twice = _nr64_twice_probability(tl.minimum(total, 16777216.0).to(tl.int32), seeds_ptr)
    else:
        # Preserve the integer path for unusual scale inputs.
        twice = _nr64_resident_twice(
            packed, pair_weight.to(tl.float32, bitcast=True), seeds_ptr, usable, BYTE_WIDTH, TILE, True,
        )
    p_low = _nr64_probability(low_exp, twice).to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32)
    p_high = _nr64_probability(high_exp, twice).to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32)
    pair_prob = ((p_high << 16) | (p_low & 65535)).to(tl.float32, bitcast=True)
    zero_row = usable & (twice == 0)
    for tile in tl.static_range(2):
        unit_tile = first_unit if tile == 0 else second_unit
        # A unit weight faces a row peak of 2**15 and rounds to UINT8 zero.
        if zero_row | unit_tile:
            words = tl.full((TILE,), 0, tl.int32)
        else:
            block = _extract_npu_slice(packed, [tile * TILE], [TILE], [1]).to(tl.int32)
            words = tl.gather(pair_prob, block, axis=0).to(tl.int32, bitcast=True)
        tl.store(out_words + row * BYTE_WIDTH + tile * TILE + columns, words)


@triton.jit
def _nr64_load_weight(codes, table, OFFSET: tl.constexpr):
    block = _extract_npu_slice(codes, [OFFSET], [8192], [1])
    indices = block.to(tl.uint8, bitcast=True).to(tl.int32)
    return tl.gather(table, indices, axis=0)


@triton.jit
def _nr64_pair_sum(left, right):
    # Each weight is an integer power of two. Adding the two tiles in FP32
    # before reducing preserves every integer total below the UINT8 cutoff.
    return tl.sum(left.to(tl.float32) + right.to(tl.float32), axis=0)


@triton.jit
def _nr64_load_weight_and_sum(codes, table, OFFSET: tl.constexpr):
    weight = _nr64_load_weight(codes, table, OFFSET)
    return weight, tl.sum(weight.to(tl.float32), axis=0)


@triton.jit
def _nr64_write_zeros(output, cols):
    zero = tl.full((8192,), 0, tl.float16)
    for tile in tl.static_range(4):
        tl.store(output + tile * 8192 + cols, zero)


@triton.jit
def _nr64_rounding_base(twice):
    # Power-of-two weights place ties at a single exponent for each row.
    lowbit = twice & -twice
    tie_has_odd_floor = (twice & (lowbit << 1)) != 0
    even = tl.full((), 1024.0, tl.float16)
    odd = tl.full((), 1025.0, tl.float16)
    return tl.where(tie_has_odd_floor, even, odd)


@triton.jit
def _nr64_write_weight(output, weight, factor, base):
    # FP16 has unit spacing at base + weight * factor. The parity of
    # base makes ties-to-even on that sum round probability codes up.
    rounded = (weight * factor + base).to(tl.float16)
    probability = rounded - base
    values = probability * tl.full((), 1.0 / 255.0, tl.float16)
    tl.store(output, values)


@triton.jit
def _nr64_resident_early(
    codes_ptr, scales_ptr, seeds_ptr, out_ptr,
    WIDTH: tl.constexpr, TILE: tl.constexpr, REUSE_CODES: tl.constexpr,
):
    tl.static_assert(WIDTH == 32768 and TILE == 8192 and REUSE_CODES)
    row = tl.program_id(0)
    scale = tl.load(scales_ptr + row) * 1.4426950408889634
    if (scale >= 0.0) & (scale < float("inf")):
        codes = tle.load(codes_ptr + row * 32768 + tl.arange(0, 32768), is_async=False)
        maximum = tl.max(codes, axis=0).to(tl.int32)
        # Index by the raw INT8 byte, avoiding a per-element bias before vgather.
        signed_codes = tl.arange(0, 256).to(tl.uint8).to(tl.int8, bitcast=True)
        exponents = _nr64_exponent(signed_codes, maximum, scale)
        table = ((142 - exponents) << 23).to(tl.float32, bitcast=True).to(tl.float16)
        lane = tl.arange(0, 8192)
        output = out_ptr + row * 32768

        # Each unvisited weight is at least one. A total of at least 2**24 yields
        # a zero UINT8 code even for the largest weight.
        first = _nr64_load_weight(codes, table, 0)
        second = _nr64_load_weight(codes, table, 8192)
        total = _nr64_pair_sum(first, second)
        if total + 16384 >= (1 << 24):
            _nr64_write_zeros(output, lane)
        else:
            third, subtotal2 = _nr64_load_weight_and_sum(codes, table, 16384)
            total += subtotal2
            if total + 8192 >= (1 << 24):
                _nr64_write_zeros(output, lane)
            else:
                fourth, subtotal3 = _nr64_load_weight_and_sum(codes, table, 24576)
                complete = tl.minimum(total + subtotal3, 16777216.0).to(tl.int32)
                twice = _nr64_twice_probability(complete, seeds_ptr)
                factor = (twice.to(tl.float32) * (1.0 / 65536.0)).to(tl.float16)
                base = _nr64_rounding_base(twice)
                _nr64_write_weight(output + lane, first, factor, base)
                _nr64_write_weight(output + 8192 + lane, second, factor, base)
                _nr64_write_weight(output + 16384 + lane, third, factor, base)
                _nr64_write_weight(output + 24576 + lane, fourth, factor, base)
    else:
        _nr64_fused_row(codes_ptr, scales_ptr, seeds_ptr, out_ptr, WIDTH, TILE, REUSE_CODES)


@triton.jit
def _nr64_tile_maximum(codes, OFFSET: tl.constexpr, TILE: tl.constexpr):
    return tl.max(_extract_npu_slice(codes, [OFFSET], [TILE], [1]), axis=0).to(tl.int32)


@triton.jit
def _nr64_clipped_tile_weights(codes, table, clipped, OFFSET: tl.constexpr):
    if clipped:
        weights = tl.full((8192,), 0.0, tl.float16)
        total = tl.full((), 8192.0, tl.float32)
    else:
        weights, total = _nr64_load_weight_and_sum(codes, table, OFFSET)
    return weights, total


@triton.jit
def _nr64_resident_clipped(codes_ptr, scales_ptr, seeds_ptr, out_ptr):
    row = tl.program_id(0)
    scale = tl.load(scales_ptr + row) * 1.4426950408889634
    if (scale >= 0.0) & (scale < float("inf")):
        codes = tle.load(codes_ptr + row * 32768 + tl.arange(0, 32768), is_async=False)
        max0 = _nr64_tile_maximum(codes, 0, 8192)
        max1 = _nr64_tile_maximum(codes, 8192, 8192)
        max2 = _nr64_tile_maximum(codes, 16384, 8192)
        max3 = _nr64_tile_maximum(codes, 24576, 8192)
        maximum = tl.maximum(tl.maximum(max0, max1), tl.maximum(max2, max3))
        clipped0 = _nr64_exponent(max0, maximum, scale) == 15
        clipped1 = _nr64_exponent(max1, maximum, scale) == 15
        clipped2 = _nr64_exponent(max2, maximum, scale) == 15
        clipped3 = _nr64_exponent(max3, maximum, scale) == 15

        signed_codes = tl.arange(0, 256).to(tl.uint8).to(tl.int8, bitcast=True)
        exponent = _nr64_exponent(signed_codes, maximum, scale)
        table = ((142 - exponent) << 23).to(tl.float32, bitcast=True).to(tl.float16)
        lane = tl.arange(0, 8192)
        output = out_ptr + row * 32768
        first, total0 = _nr64_clipped_tile_weights(codes, table, clipped0, 0)
        second, total1 = _nr64_clipped_tile_weights(codes, table, clipped1, 8192)
        total = total0 + total1
        if total + 16384 >= (1 << 24):
            _nr64_write_zeros(output, lane)
        else:
            third, total2 = _nr64_clipped_tile_weights(codes, table, clipped2, 16384)
            total += total2
            if total + 8192 >= (1 << 24):
                _nr64_write_zeros(output, lane)
            else:
                fourth, total3 = _nr64_clipped_tile_weights(codes, table, clipped3, 24576)
                complete = tl.minimum(total + total3, 16777216.0).to(tl.int32)
                twice = _nr64_twice_probability(complete, seeds_ptr)
                factor = (twice.to(tl.float32) * (1.0 / 65536.0)).to(tl.float16)
                base = _nr64_rounding_base(twice)
                # A unit weight's UINT8 code is zero. Use the same epilogue for all tiles.
                _nr64_write_weight(output + lane, first, factor, base)
                _nr64_write_weight(output + 8192 + lane, second, factor, base)
                _nr64_write_weight(output + 16384 + lane, third, factor, base)
                _nr64_write_weight(output + 24576 + lane, fourth, factor, base)
    else:
        _nr64_fused_row(codes_ptr, scales_ptr, seeds_ptr, out_ptr, 32768, 8192, True)


@triton.jit
def _nr64_resident_sparse_dispatch(codes, scales, seeds, out, WIDTH: tl.constexpr,
                                     TILE: tl.constexpr, REUSE_CODES: tl.constexpr):
    tl.static_assert(WIDTH == 32768 and TILE == 8192 and REUSE_CODES)
    row = tl.program_id(0)
    base = codes + row * 32768
    first = tl.load(base)
    # The probe selects a schedule. Each tile still has an exact bound check.
    if first <= -112:
        _nr64_resident_clipped(codes, scales, seeds, out)
    else:
        _nr64_resident_early(codes, scales, seeds, out, 32768, 8192, True)


@triton.jit
def _weights(codes, maximum, scale, valid, ROUND_LOG2: tl.constexpr, LEGACY: tl.constexpr,
             NATURAL_EXP: tl.constexpr = False):
    distance = tl.maximum(maximum - codes.to(tl.int32), 0).to(tl.float32) * scale
    if ROUND_LOG2:
        exponent = _rounded_exponent(distance, LEGACY)
        weight = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    elif NATURAL_EXP:
        weight = tl.exp(-distance)
    else:
        weight = tl.exp2(-distance)
    return tl.where(valid, weight, 0.0)


@triton.jit
def _load_row_tile(codes_ptr, row, start, length, ROW_STRIDE: tl.constexpr,
                   PACKED: tl.constexpr, BLOCK: tl.constexpr, FULL_TILE: tl.constexpr = False):
    if PACKED and BLOCK > 1:
        # Move each packed byte once, then expand the two signed nibbles in the tile.
        byte = start // 2 + tl.arange(0, BLOCK // 2)
        byte_length = (tl.maximum(length, 0) + 1) // 2
        packed = tle.load(codes_ptr + row * ROW_STRIDE + byte, byte < byte_length, other=0, is_async=False)
        return unpack_int4_bytes(packed)
    columns = start + tl.arange(0, BLOCK)
    if FULL_TILE:
        return tle.load(codes_ptr + row * ROW_STRIDE + columns, is_async=False)
    return load_codes(codes_ptr, row, columns, columns < length, ROW_STRIDE, PACKED, False)


@triton.jit
def _softmax(
    codes_ptr, scales_ptr, lengths_ptr, output_ptr, WIDTH: tl.constexpr, ROW_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    PACKED: tl.constexpr, MASKED: tl.constexpr, ROUND_LOG2: tl.constexpr, LEGACY: tl.constexpr, BLOCK: tl.constexpr,
    NATURAL_EXP: tl.constexpr = False,
):
    row = tl.program_id(0)
    scale = tl.load(scales_ptr + row)
    if not NATURAL_EXP:
        scale *= 1.4426950408889634
    if MASKED:
        length = tl.minimum(tl.load(lengths_ptr + row), WIDTH)
    else:
        length = WIDTH
    columns = tl.arange(0, BLOCK)
    if WIDTH <= BLOCK:
        valid = columns < length
        codes = _load_row_tile(codes_ptr, row, 0, length, ROW_STRIDE, PACKED, BLOCK)
        if NATURAL_EXP:
            maximum = tl.max(tl.where(valid, codes.to(tl.float32), -128.0), axis=0)
        else:
            maximum = tl.max(tl.where(valid, codes, tl.full((), -128, tl.int8)), axis=0).to(tl.int32)
        weight = _weights(codes, maximum, scale, valid, ROUND_LOG2, LEGACY, NATURAL_EXP)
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
            total += tl.sum(_weights(codes, maximum, scale, valid, ROUND_LOG2, LEGACY, NATURAL_EXP), axis=0)
        factor = 1.0 / tl.maximum(total, 1.0)
        for tile in range(tl.cdiv(WIDTH, BLOCK)):
            indices = tile * BLOCK + columns
            valid = indices < length
            codes = _load_row_tile(codes_ptr, row, tile * BLOCK, length, ROW_STRIDE, PACKED, BLOCK)
            weight = _weights(codes, maximum, scale, valid, ROUND_LOG2, LEGACY, NATURAL_EXP)
            tl.store(output_ptr + row * OUT_STRIDE + indices, weight * factor, indices < WIDTH)


@triton.jit
def _softmax_resident_int8(codes_ptr, scales_ptr, output_ptr, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, TILE)
    scale = tl.load(scales_ptr + row)
    # Complementing signed codes reverses their order and adds a constant to the row.
    sign_mask = tl.where(scale < 0.0, -1, 0).to(tl.int8)
    scale = tl.abs(scale)
    left = tl.load(codes_ptr + row * WIDTH + columns) ^ sign_mask
    if WIDTH == 2 * TILE:
        right = tl.load(codes_ptr + row * WIDTH + TILE + columns) ^ sign_mask
        peak = tl.maximum(tl.max(left, axis=0), tl.max(right, axis=0)).to(tl.float16)
        # Above 32, any non-maximum integer code has a weight below the FP16 range.
        scale = tl.minimum(scale, 32.0).to(tl.float16)
        left_weight = tl.exp((left.to(tl.float16) - peak) * scale).to(tl.float16)
        right_weight = tl.exp((right.to(tl.float16) - peak) * scale).to(tl.float16)
        total = tl.sum(left_weight.to(tl.float32), axis=0) + tl.sum(right_weight.to(tl.float32), axis=0)
        factor = 1.0 / tl.maximum(total, 1.0)
        tl.store(output_ptr + row * WIDTH + columns, left_weight.to(tl.float32) * factor)
        tl.store(output_ptr + row * WIDTH + TILE + columns, right_weight.to(tl.float32) * factor)
    else:
        peak = tl.max(left, axis=0).to(tl.float32)
        weights = tl.exp((left.to(tl.float32) - peak) * scale)
        factor = 1.0 / tl.maximum(tl.sum(weights, axis=0), 1.0)
        tl.store(output_ptr + row * WIDTH + columns, weights * factor)


@triton.jit
def _s5000_softmax_int8_fp16(
    codes_ptr, scales_ptr, output_ptr, WIDTH: tl.constexpr,
    PAIRED_INPUT: tl.constexpr, PAIRED_OUTPUT: tl.constexpr,
):
    row = tl.program_id(0)
    pair = tl.arange(0, WIDTH // 2)
    signed_scale = tl.load(scales_ptr + row)
    scale = tl.abs(signed_scale)
    flip = tl.where(signed_scale < 0.0, -1, 0).to(tl.int8)
    if PAIRED_INPUT:
        word = tl.load(codes_ptr + row * (WIDTH // 2) + pair)
        bits = (word ^ flip.to(tl.int16)).to(tl.uint16, bitcast=True).to(tl.uint32)
        low_code = (bits & 255).to(tl.int8)
        high_code = (bits >> 8).to(tl.int8)
    else:
        low_code = tl.load(codes_ptr + row * WIDTH + 2 * pair) ^ flip
        high_code = tl.load(codes_ptr + row * WIDTH + 2 * pair + 1) ^ flip

    # Small scales bound every logit to [-32, 32], so the FP32 sum stays finite.
    if scale <= 0.25:
        peak = 0.0
    else:
        peak = tl.max(tl.maximum(low_code, high_code), axis=0).to(tl.float32)
    log2_scale = tl.minimum(scale, 32.0) * 1.4426950408889634
    low_weight = tl.exp2((low_code.to(tl.float32) - peak) * log2_scale)
    high_weight = tl.exp2((high_code.to(tl.float32) - peak) * log2_scale)
    inverse = 1.0 / tl.sum(low_weight + high_weight, axis=0)
    low = (low_weight * inverse).to(tl.float16)
    high = (high_weight * inverse).to(tl.float16)
    if PAIRED_OUTPUT:
        words = low.to(tl.uint16, bitcast=True).to(tl.uint32)
        words |= high.to(tl.uint16, bitcast=True).to(tl.uint32) << 16
        tl.store(output_ptr + row * (WIDTH // 2) + pair, words)
    else:
        tl.store(output_ptr + row * WIDTH + 2 * pair, low)
        tl.store(output_ptr + row * WIDTH + 2 * pair + 1, high)


@triton.jit
def _softmax_resident_int4(codes_ptr, scales_ptr, output_words, BYTES: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    scale = tl.load(scales_ptr + row)
    sign_mask = tl.where(scale < 0.0, 255, 0).to(tl.uint8)
    scale = tl.abs(scale)
    packed = tl.load(codes_ptr + row * BYTES + tl.arange(0, BYTES)) ^ sign_mask
    # A fixed anchor is safe while the full INT4 exponent range fits in FP32.
    peak = tl.full((), 7, tl.int32)
    if scale > 4.0:
        peak = tl.full((), -8, tl.int32)
        for tile in tl.static_range(BYTES // TILE):
            biased = _extract_npu_slice(packed, [tile * TILE], [TILE], [1]).to(tl.int16) ^ 136
            edge = tl.max(tl.maximum(biased & 15, biased >> 4), axis=0).to(tl.int32) - 8
            peak = tl.maximum(peak, edge)
    byte = tl.arange(0, 256)
    lo = ((byte & 15) ^ 8) - 8
    hi = ((byte >> 4) ^ 8) - 8
    left = tl.exp(tl.minimum((lo - peak).to(tl.float32) * scale, 0.0))
    right = tl.exp(tl.minimum((hi - peak).to(tl.float32) * scale, 0.0))
    pair_weight = left + right
    total = tl.full((), 0, tl.float32)
    for tile in tl.static_range(BYTES // TILE):
        indices = _extract_npu_slice(packed, [tile * TILE], [TILE], [1]).to(tl.int32)
        total += tl.sum(tl.gather(pair_weight, indices, axis=0), axis=0)
    factor = 1.0 / tl.where(total > 0.0, total, 1.0)
    lo_word = (left * factor).to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
    hi_word = (right * factor).to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
    pair_output = (lo_word | (hi_word << 16)).to(tl.float32, bitcast=True)
    columns = tl.arange(0, TILE)
    for tile in tl.static_range(BYTES // TILE):
        indices = _extract_npu_slice(packed, [tile * TILE], [TILE], [1]).to(tl.int32)
        values = tl.gather(pair_output, indices, axis=0).to(tl.int32, bitcast=True)
        tl.store(output_words + row * BYTES + tile * TILE + columns, values)


@triton.jit
def _softmax_tiled(
    codes_ptr, scales_ptr, lengths_ptr, output_ptr, stats_ptr,
    WIDTH: tl.constexpr, ROW_STRIDE: tl.constexpr, OUT_STRIDE: tl.constexpr,
    PACKED: tl.constexpr, MASKED: tl.constexpr,
    TILE: tl.constexpr, TILE_COUNT: tl.constexpr, STATS_BLOCK: tl.constexpr, SAVE_STATS: tl.constexpr,
    STATS_STRIDE: tl.constexpr = 1, CACHE_WEIGHTS: tl.constexpr = False, NATURAL_EXP: tl.constexpr = False,
):
    program = tl.program_id(0)
    row, tile = program // TILE_COUNT, program % TILE_COUNT
    columns = tile * TILE + tl.arange(0, TILE)
    scale = tl.load(scales_ptr + row)
    if not CACHE_WEIGHTS and not NATURAL_EXP:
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
            local_weights = _weights(codes, maximum, scale, valid, False, False, NATURAL_EXP)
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
            delta = (maxima - maximum).to(tl.float32) * scale
            factors = tl.exp(delta) if NATURAL_EXP else tl.exp2(delta)
            total = tl.sum(sums * factors, axis=0)
            weights = _weights(codes, maximum, scale, valid, False, False, NATURAL_EXP)
            normalized = weights / tl.maximum(total, 1.0)
            tl.store(dest, normalized, columns < WIDTH)


@triton.jit
def _kunlun_softmax_tile(
    codes, steps, lengths, peaks, masses, totals, output,
    WIDTH: tl.constexpr, TILE: tl.constexpr, TILES: tl.constexpr,
    MASKED: tl.constexpr, SAVE_STATS: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * TILE + tl.arange(0, TILE)
    length = tl.minimum(WIDTH, tl.load(lengths + row)) if MASKED else WIDTH
    in_bounds = col < WIDTH
    valid = col < length
    value = tl.load(codes + row * WIDTH + col, in_bounds, 0).to(tl.float32)
    step = tl.load(steps + row)
    if SAVE_STATS:
        peak = tl.max(tl.where(valid, value, -128.0), 0)
        weight = tl.where(valid, tl.exp((tl.where(valid, value, peak) - peak) * step), 0.0)
        stat = (row * TILES + tile) * 16
        tl.store(peaks + stat, peak)
        tl.store(masses + stat, tl.sum(weight, 0))
    else:
        peak = tl.load(totals + row * 2)
        inv_mass = tl.load(totals + row * 2 + 1)
        weight = tl.where(valid, tl.exp((tl.where(valid, value, peak) - peak) * step), 0.0)
        tl.store(output + row * WIDTH + col, weight * inv_mass, in_bounds)


@triton.jit
def _kunlun_softmax_merge(steps, peaks, masses, totals, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    stat = (row * TILES + tile) * 16
    maxima = tl.load(peaks + stat, tile < TILES, -128.0)
    sums = tl.load(masses + stat, tile < TILES, 0.0)
    step = tl.load(steps + row)
    peak = tl.max(maxima, 0)
    total = tl.sum(sums * tl.exp((maxima - peak) * step), 0)
    tl.store(totals + row * 2, peak)
    tl.store(totals + row * 2 + 1, 1.0 / tl.maximum(total, 1.0))


def _launch_kunlun_softmax(logits, lengths, out, rows):
    if (lengths is None and logits.width == 32768 and rows % 16 == 0
            and logits.scales.dtype == torch.float32 and out.dtype == torch.float16
            and triton.runtime.driver.active.get_current_target().arch == 3):
        from .kunlun_softmax import softmax_int8_32k

        return softmax_int8_32k(logits.codes, logits.scales, out, rows)

    # Keep the short statistics reduction separate from the long tiles.
    tile = min(4096, triton.next_power_of_2(logits.width))
    tiles = triton.cdiv(logits.width, tile)
    device = logits.codes.device
    peaks = torch.empty((rows, tiles, 16), dtype=torch.float32, device=device)
    masses = torch.empty_like(peaks)
    totals = torch.empty((rows, 2), dtype=torch.float32, device=device)
    length_buffer = lengths if lengths is not None else logits.scales
    args = (
        logits.codes, logits.scales, length_buffer, peaks, masses, totals, out,
        logits.width, tile, tiles, lengths is not None,
    )
    _kunlun_softmax_tile[(rows, tiles)](*args, True)
    _kunlun_softmax_merge[(rows,)](logits.scales, peaks, masses, totals, tiles, triton.next_power_of_2(tiles))
    _kunlun_softmax_tile[(rows, tiles)](*args, False)
    return out


@triton.jit
def _nr64_dense_peak(codes_ptr, stats_ptr, WIDTH: tl.constexpr,
                     TILE_COUNT: tl.constexpr, STATS_STRIDE: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, WIDTH)
    codes = tle.load(codes_ptr + row * WIDTH + columns, is_async=False)
    maximum = tl.max(codes, axis=0).to(tl.int32)
    tl.store(stats_ptr + row * (2 * TILE_COUNT * STATS_STRIDE), maximum)


@triton.jit
def _nr64_row_reduce(stats_ptr, seeds_ptr, TILE_COUNT: tl.constexpr, STATS_BLOCK: tl.constexpr,
                     STATS_STRIDE: tl.constexpr, RECIPROCAL: tl.constexpr):
    row = tl.program_id(0)
    tiles = tl.arange(0, STATS_BLOCK)
    stats = stats_ptr + row * (2 * TILE_COUNT * STATS_STRIDE)
    # Once tile maxima are reduced, their first two slots hold the row maximum and reciprocal factor.
    if RECIPROCAL:
        sums = tl.load(stats + (TILE_COUNT + tiles) * STATS_STRIDE, tiles < TILE_COUNT, other=0)
        twice = _nr64_twice_probability(tl.sum(sums, axis=0), seeds_ptr)
        tl.store(stats + STATS_STRIDE, twice)
    else:
        maxima = tl.load(stats + tiles * STATS_STRIDE, tiles < TILE_COUNT, other=-128)
        tl.store(stats, tl.max(maxima, axis=0))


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


def low_bit_softmax(
    logits: QuantizedRows, *, lengths: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float16, out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute standard Softmax directly from low-bit codes and row scales."""
    return _launch_softmax(logits, lengths, output_dtype, out, round_log2=False, legacy_exp15=False)


def log2_softmax(
    logits: QuantizedRows, *, lengths: torch.Tensor | None = None, legacy_exp15: bool = False,
    output_dtype: torch.dtype = torch.float16, out: torch.Tensor | None = None, tiled: bool = False, nr64: bool = False,
) -> torch.Tensor:
    """Normalize rounded log2 weights. NR64 returns dequantized legacy UINT8 probabilities."""
    if nr64 and logits.width >= 65536:
        raise ValueError("NR64 needs a 15-bit weight sum below 2**31")
    return _launch_softmax(logits, lengths, output_dtype, out, round_log2=True, legacy_exp15=legacy_exp15,
                           tiled_log2=tiled, nr64=nr64)


def _launch_softmax(logits, lengths, output_dtype, out, *, round_log2, legacy_exp15, tiled_log2=False, nr64=False):
    validate_lengths(logits, lengths)
    if logits.page_strided:
        raise ValueError("softmax requires contiguous score rows")
    if logits.codes.device.type == "cpu":
        raise ValueError("use an accelerator tensor for the Triton-TLE kernel")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("the output must have FP16, BF16 or FP32 dtype")
    shape = (*logits.scales.shape, logits.width)
    if out is None:
        out = torch.empty(shape, device=logits.codes.device, dtype=output_dtype)
    elif (out.shape != shape or out.dtype != output_dtype or out.device != logits.codes.device
          or not out.is_contiguous()):
        raise ValueError("out must match the requested shape, dtype, device and row-major layout")
    num_rows = math.prod(logits.scales.shape)
    if not num_rows:
        return out
    target = out
    stride = logits.width
    on_npu = logits.codes.device.type == "npu"
    if on_npu:
        # Keep independent NPU program writes on separate output cache lines.
        alignment = 64 // out.element_size()
        stride = triton.cdiv(stride, alignment) * alignment
        if stride != logits.width or out.data_ptr() % 64:
            target = torch.empty((num_rows, stride), device=out.device, dtype=out.dtype)
    resident_npu = (on_npu and target is out and lengths is None and not round_log2
                    and output_dtype == torch.float16 and logits.width in (8192, 32768)
                    and _supports_resident_softmax(logits.codes.device))
    if resident_npu and logits.bits == 8:
        _softmax_resident_int8[(num_rows, 1, 1)](
            logits.codes, logits.scales, out, logits.width, min(logits.width, 16384),
            num_warps=4, multibuffer=False,
        )
        return out
    if resident_npu and logits.bits == 4 and _extract_npu_slice is not None:
        _softmax_resident_int4[(num_rows, 1, 1)](
            logits.codes, logits.scales, out.view(torch.int32), logits.width // 2, 4096,
            num_warps=4, multibuffer=False,
        )
        return out
    if (logits.codes.device.type == "musa" and logits.bits == 8 and logits.width == 32768
            and lengths is None and not round_log2 and output_dtype == torch.float16
            and torch.musa.get_device_name(logits.codes.device) == "MTT S5000"):
        paired_input = logits.codes.data_ptr() % 2 == 0
        paired_output = out.data_ptr() % 4 == 0
        codes = logits.codes.view(torch.int16) if paired_input else logits.codes
        output = out.view(torch.int32) if paired_output else out
        _s5000_softmax_int8_fp16[(num_rows,)](
            codes, logits.scales, output, logits.width, paired_input, paired_output, num_warps=32,
        )
        return out
    wide_npu = (on_npu and logits.bits == 8 and logits.width in (8192, 32768)
                and not round_log2 and lengths is None and output_dtype == torch.float16)
    natural_exp = logits.codes.device.type == "cuda" and not round_log2 and tle.is_kunlun_backend()
    if natural_exp and logits.bits == 8 and logits.width > 2048:
        return _launch_kunlun_softmax(logits, lengths, out, num_rows)
    block_limit = 8192 if wide_npu else (2048 if on_npu else 32768)
    block = min(block_limit, triton.next_power_of_2(stride if nr64 else logits.width))
    length_buffer = logits.scales if lengths is None else lengths
    nr64_by_row = nr64 and on_npu and logits.width >= 32768
    dense_nr64 = nr64_by_row and logits.bits == 8 and logits.width == 32768 and lengths is None
    packed_nr64 = (nr64_by_row and logits.bits == 4 and logits.width == 32768 and lengths is None
                   and _extract_npu_slice is not None)
    if packed_nr64 and target is out and output_dtype == torch.float16:
        _nr64_packed_row[(num_rows, 1, 1)](
            logits.codes, logits.scales, _nr64_seeds(logits.codes.device), out.view(torch.int32),
            logits.width // 2, 8192, num_warps=4, multibuffer=False,
        )
        return out
    if dense_nr64 and target is out and output_dtype == torch.float16:
        if _extract_npu_slice is not None and torch.npu.get_device_name(logits.codes.device) == "Ascend910_9382":
            from .softmax_ascend import launch_nr64

            launch_nr64(logits, out)
            return out
        kernel = _nr64_resident_sparse_dispatch if _extract_npu_slice is not None else _nr64_fused_row
        kernel[(num_rows, 1, 1)](
            logits.codes, logits.scales, _nr64_seeds(logits.codes.device), out,
            logits.width, 8192, REUSE_CODES=_extract_npu_slice is not None, num_warps=4, multibuffer=False,
        )
        return out
    cache_weights = wide_npu and logits.width == 32768
    tile = 16384 if cache_weights else (8192 if dense_nr64 else min(block, 2048))
    tiles = triton.cdiv(logits.width, tile)
    use_log2_tiles = nr64 or (tiled_log2 and 1 < tiles <= block_limit)
    launch = {"multibuffer": False} if wide_npu else {}
    if use_log2_tiles or (logits.width > block and not round_log2):
        stats_dtype = torch.int32 if nr64 else torch.float32
        # Each NPU tile owns a separate 64-byte region for each statistic it writes.
        stats_stride = 16 if cache_weights or (on_npu and nr64) else 1
        stats = torch.empty((num_rows, 2, tiles, stats_stride), device=logits.codes.device, dtype=stats_dtype)
        grid = (num_rows * tiles, 1, 1)
        inputs = (logits.codes, logits.scales, length_buffer, target, stats)
        layout = (logits.width, logits.codes.shape[-1], stride, logits.bits == 4, lengths is not None)
        shape_args = (tile, tiles, triton.next_power_of_2(tiles))
        if use_log2_tiles:
            seeds = _nr64_seeds(logits.codes.device) if nr64 else logits.scales
            row_grid = (num_rows, 1, 1)
            for phase in (0, 1, 2):
                if phase == 0 and dense_nr64:
                    _nr64_dense_peak[row_grid](
                        logits.codes, stats, logits.width, tiles, stats_stride, num_warps=4, multibuffer=False,
                    )
                    continue
                _log2_softmax_tiled[grid](
                    *inputs, seeds, *layout, legacy_exp15, *shape_args, stats_stride, phase, nr64, nr64_by_row,
                    num_warps=4,
                )
                if nr64_by_row and phase < 2:
                    _nr64_row_reduce[row_grid](
                        stats, seeds, tiles, shape_args[2], stats_stride, phase == 1, num_warps=4,
                    )
        else:
            for save_stats in (True, False):
                _softmax_tiled[grid](*inputs, *layout, *shape_args, save_stats, stats_stride, cache_weights, natural_exp,
                                     num_warps=4, **launch)
    else:
        warps = 8 if block >= 4096 else 4
        if wide_npu:
            warps = 4
        if logits.codes.device.type == "cuda" and logits.bits == 8 and block == 32768:
            warps = 16
        _softmax[(num_rows, 1, 1)](
            logits.codes, logits.scales, length_buffer, target, logits.width, logits.codes.shape[-1], stride,
            logits.bits == 4, lengths is not None, round_log2, legacy_exp15, block, natural_exp,
            num_warps=warps, **launch,
        )
    if target is not out:
        out.view(num_rows, logits.width).copy_(target[:, :logits.width])
    return out
