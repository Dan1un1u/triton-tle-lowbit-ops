"""Try fitting an exact Q11 weight expression to each row's legacy FP32 exponents."""

import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from quant_attention import softmax as old


@triton.jit
def fit_q11(maximum, scale):
    distance = tl.arange(0, 256)
    exponent = old._nr64_exponent(maximum - distance, maximum, scale)
    cap = tl.minimum(tl.min(tl.where(exponent == 15, distance, 255), axis=0), maximum + 128)
    slope = tl.minimum(scale * 2048.0 + .5, 32767.0).to(tl.int32)
    offset = (exponent << 11) - distance * slope
    lower = tl.max(tl.where(distance <= cap, offset, -2147483647), axis=0)
    upper = tl.min(tl.where(distance <= cap, offset, 2147483647), axis=0) + 2047
    return slope, lower, cap, lower <= upper


@triton.jit
def eligible(row_codes, scale):
    return (tl.load(row_codes) > -112) & (scale >= 0.0625) & (scale < float("inf"))


@triton.jit
def plan_weights(codes, scales, plans):
    row = tl.program_id(0)
    row_codes = codes + row * 32768
    scale = tl.load(scales + row) * 1.4426950408889634
    field = tl.arange(0, 16)
    if eligible(row_codes, scale):
        raw = tle.load(row_codes + tl.arange(0, 32768), is_async=False)
        maximum = tl.max(raw, axis=0).to(tl.int32)
        slope, bias, cap, fit = fit_q11(maximum, scale)
        data = tl.where(field == 0, fit.to(tl.int32), 0)
        data = tl.where(field == 1, maximum, data)
        data = tl.where(field == 2, slope, data)
        data = tl.where(field == 3, bias, data)
        data = tl.where(field == 4, cap, data)
    else:
        data = tl.full((16,), 0, tl.int32)
    tl.store(plans + row * 16 + field, data)


@triton.jit
def calculate_weight(codes, maximum, slope, bias, cap):
    distance = tl.minimum(maximum.to(tl.int16) - codes.to(tl.int16), cap.to(tl.int16))
    # The fitted interval keeps the product and the sum in signed INT16.
    fraction = distance * slope.to(tl.int16) + bias.to(tl.int16)
    exponent = fraction >> tl.full((), 11, tl.int16)
    bits = (tl.full((), 30, tl.int16) - exponent) << tl.full((), 10, tl.int16)
    return bits.to(tl.float16, bitcast=True)


@triton.jit
def check_codes(plans, output):
    row = tl.program_id(0)
    plan = plans + row * 16
    lane = tl.arange(0, 256)
    if tl.load(plan) != 0:
        maximum = tl.load(plan + 1)
        value = calculate_weight(maximum - lane, maximum, tl.load(plan + 2), tl.load(plan + 3), tl.load(plan + 4))
    else:
        value = tl.full((256,), 0, tl.float16)
    tl.store(output + row * 256 + lane, value)


@triton.jit
def _tile_weight(codes, maximum, slope, bias, cap, OFFSET: tl.constexpr):
    tile = old._extract_npu_slice(codes, [OFFSET], [8192], [1])
    return calculate_weight(tile, maximum, slope, bias, cap)


@triton.jit
def _fixed_body(codes, maximum, slope, bias, cap, seeds, output):
    lane = tl.arange(0, 8192)
    first = _tile_weight(codes, maximum, slope, bias, cap, 0)
    second = _tile_weight(codes, maximum, slope, bias, cap, 8192)
    total = old._nr64_pair_sum(first, second)
    if total + 16384.0 >= 16777216.0:
        old._nr64_write_zeros(output, lane)
    else:
        third = _tile_weight(codes, maximum, slope, bias, cap, 16384)
        total += tl.sum(third.to(tl.float32), axis=0)
        if total + 8192.0 >= 16777216.0:
            old._nr64_write_zeros(output, lane)
        else:
            fourth = _tile_weight(codes, maximum, slope, bias, cap, 24576)
            complete = tl.minimum(total + tl.sum(fourth.to(tl.float32), axis=0), 16777216.0).to(tl.int32)
            twice = old._nr64_twice_probability(complete, seeds)
            factor = (twice.to(tl.float32) * (1.0 / 65536.0)).to(tl.float16)
            base = old._nr64_rounding_base(twice)
            old._nr64_write_weight(output + lane, first, factor, base)
            old._nr64_write_weight(output + 8192 + lane, second, factor, base)
            old._nr64_write_weight(output + 16384 + lane, third, factor, base)
            old._nr64_write_weight(output + 24576 + lane, fourth, factor, base)


@triton.jit
def nr64_fixed(codes, scales, seeds, plans, out, INLINE: tl.constexpr):
    row = tl.program_id(0)
    row_codes = codes + row * 32768
    if INLINE:
        scale = tl.load(scales + row) * 1.4426950408889634
        if eligible(row_codes, scale):
            raw = tle.load(row_codes + tl.arange(0, 32768), is_async=False)
            maximum = tl.max(raw, axis=0).to(tl.int32)
            slope, bias, cap, fit = fit_q11(maximum, scale)
            if fit:
                _fixed_body(raw, maximum, slope, bias, cap, seeds, out + row * 32768)
            else:
                old._nr64_resident_early(codes, scales, seeds, out, 32768, 8192, True)
        else:
            old._nr64_resident_sparse_dispatch(codes, scales, seeds, out, 32768, 8192, True)
    else:
        plan = plans + row * 16
        if tl.load(plan) != 0:
            raw = tle.load(row_codes + tl.arange(0, 32768), is_async=False)
            _fixed_body(raw, tl.load(plan + 1), tl.load(plan + 2), tl.load(plan + 3), tl.load(plan + 4),
                        seeds, out + row * 32768)
        else:
            old._nr64_resident_sparse_dispatch(codes, scales, seeds, out, 32768, 8192, True)


@triton.jit
def nr64_signed_only(codes, scales, seeds, plans, out):
    row = tl.program_id(0)
    plan = plans + row * 16
    raw = tle.load(codes + row * 32768 + tl.arange(0, 32768), is_async=False)
    _fixed_body(raw, tl.load(plan + 1), tl.load(plan + 2), tl.load(plan + 3), tl.load(plan + 4),
                seeds, out + row * 32768)


@triton.jit
def weight_tile(codes, scales, plans, sums, TILE: tl.constexpr, DIRECT: tl.constexpr):
    task = tl.program_id(0)
    row = task // (32768 // TILE)
    start = (task % (32768 // TILE)) * TILE
    raw = tle.load(codes + row * 32768 + start + tl.arange(0, TILE), is_async=False)
    plan = plans + row * 16
    maximum = tl.load(plan + 1)
    if DIRECT:
        weight = calculate_weight(raw, maximum, tl.load(plan + 2), tl.load(plan + 3), tl.load(plan + 4))
    else:
        scale = tl.load(scales + row) * 1.4426950408889634
        table_codes = tl.arange(0, 256).to(tl.uint8).to(tl.int8, bitcast=True)
        exponent = old._nr64_exponent(table_codes, maximum, scale)
        table = ((142 - exponent) << 23).to(tl.float32, bitcast=True).to(tl.float16)
        weight = tl.gather(table, raw.to(tl.uint8, bitcast=True).to(tl.int32), axis=0)
    total = tl.minimum(tl.sum(weight.to(tl.float32), axis=0), 16777216.0).to(tl.int32)
    tl.store(sums + task * 16, total)


@triton.jit
def _choose_weight(codes, maximum, slope, bias, cap, table, fit, OFFSET: tl.constexpr):
    if fit:
        weight = _tile_weight(codes, maximum, slope, bias, cap, OFFSET)
    else:
        weight = old._nr64_load_weight(codes, table, OFFSET)
    return weight


@triton.jit
def _hybrid_body(codes, maximum, slope, bias, cap, table, fit, seeds, output):
    lane = tl.arange(0, 8192)
    first = _choose_weight(codes, maximum, slope, bias, cap, table, fit, 0)
    second = _choose_weight(codes, maximum, slope, bias, cap, table, fit, 8192)
    total = old._nr64_pair_sum(first, second)
    if total + 16384.0 >= 16777216.0:
        old._nr64_write_zeros(output, lane)
    else:
        third = _choose_weight(codes, maximum, slope, bias, cap, table, fit, 16384)
        total += tl.sum(third.to(tl.float32), axis=0)
        if total + 8192.0 >= 16777216.0:
            old._nr64_write_zeros(output, lane)
        else:
            fourth = _choose_weight(codes, maximum, slope, bias, cap, table, fit, 24576)
            complete = tl.minimum(total + tl.sum(fourth.to(tl.float32), axis=0), 16777216.0).to(tl.int32)
            twice = old._nr64_twice_probability(complete, seeds)
            factor = (twice.to(tl.float32) * (1.0 / 65536.0)).to(tl.float16)
            base = old._nr64_rounding_base(twice)
            old._nr64_write_weight(output + lane, first, factor, base)
            old._nr64_write_weight(output + 8192 + lane, second, factor, base)
            old._nr64_write_weight(output + 16384 + lane, third, factor, base)
            old._nr64_write_weight(output + 24576 + lane, fourth, factor, base)



@triton.jit
def nr64_hybrid(codes, scales, seeds, out):
    row = tl.program_id(0)
    row_codes = codes + row * 32768
    scale = tl.load(scales + row) * 1.4426950408889634
    if tl.load(row_codes) <= -112:
        old._nr64_resident_clipped(codes, scales, seeds, out)
    elif (scale >= 0.0) & (scale < float("inf")):
        raw = tle.load(row_codes + tl.arange(0, 32768), is_async=False)
        maximum = tl.max(raw, axis=0).to(tl.int32)
        if scale >= 0.0625:
            slope, bias, cap, fit = fit_q11(maximum, scale)
        else:
            slope = tl.full((), 0, tl.int32)
            bias = tl.full((), 0, tl.int32)
            cap = tl.full((), 0, tl.int32)
            fit = tl.full((), False, tl.int1)
        table_codes = tl.arange(0, 256).to(tl.uint8).to(tl.int8, bitcast=True)
        exponent = old._nr64_exponent(table_codes, maximum, scale)
        table = ((142 - exponent) << 23).to(tl.float32, bitcast=True).to(tl.float16)
        _hybrid_body(raw, maximum, slope, bias, cap, table, fit, seeds, out + row * 32768)
    else:
        old._nr64_fused_row(codes, scales, seeds, out, 32768, 8192, True)
