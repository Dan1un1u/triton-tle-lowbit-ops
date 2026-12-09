"""Ascend NR64 Softmax with exact, precomputed integer weight plans."""

from functools import lru_cache
from struct import pack, unpack

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from lowbit_ops.ops.softmax import kernels as old


STEPS = 1 << 20
FIRST = STEPS // 16
STOP = STEPS // 2


def f32(x):
    return unpack("<f", pack("<f", x))[0]


def legacy(distance, scale, fused):
    product = distance * scale
    return min(15, int(f32((product if fused else f32(product)) + 0.5)))


def fit_interval(first, stop):
    low, high = first / STEPS, stop / STEPS
    exponent = [legacy(i, low, False) for i in range(256)]
    for point, fused in ((low, True), (high, False), (high, True)):
        if any(legacy(i, point, fused) != value for i, value in enumerate(exponent)):
            return 0
    cap = exponent.index(15) if 15 in exponent else 255
    center = round((low + high) * 1024)
    for delta in (0, -1, 1, -2, 2):
        slope = center + delta
        offsets = [(exponent[i] << 11) - i * slope for i in range(cap + 1)]
        bias = max(offsets)
        if bias <= min(offsets) + 2047:
            assert 0 < slope < 2048 and 0 <= bias < 2048
            return (cap << 22) | (bias << 11) | slope
    return 0


@lru_cache(maxsize=1)
def plan_values():
    # Exclude intervals touching a threshold and both adjacent intervals.
    # FP32 rounding moves these thresholds by less than one grid interval.
    excluded = {FIRST - 1, STOP}
    for distance in range(1, 256):
        for exponent in range(1, 16):
            interval = ((2 * exponent - 1) * STEPS) // (2 * distance)
            for nearby in (interval - 1, interval, interval + 1):
                if FIRST <= nearby < STOP:
                    excluded.add(nearby)
    boundaries = sorted(excluded)
    plans = [0] * (STOP - FIRST)
    for before, after in zip(boundaries, boundaries[1:]):
        first = before + 1
        if first < after:
            plans[first - FIRST:after - FIRST] = [fit_interval(first, after)] * (after - first)
    return tuple(plans)


@lru_cache(maxsize=16)
def plan_table(device):
    return torch.tensor(plan_values(), dtype=torch.int32, device=device)


@triton.jit
def fit_q11(table, scale_ptr):
    lane = tl.arange(0, 16)
    scale = tl.load(scale_ptr + lane, lane == 0, other=0.04332169878499658) * 1.4426950408889634
    bits = scale.to(tl.int32, bitcast=True)
    leading = bits >> 23
    mantissa = (bits & 8388607) | 8388608
    index = (mantissa >> (130 - leading)) - 65536
    entries = tl.load(table + index, lane == 0, other=0)
    entry = tl.max(entries, axis=0)
    return entry & 2047, (entry >> 11) & 2047, entry >> 22, entry != 0


@triton.jit
def calculate_weight(codes, maximum, slope, bias, cap):
    distance = tl.minimum(maximum.to(tl.int16) - codes.to(tl.int16), cap.to(tl.int16))
    # The fitted interval keeps the product and the sum in signed INT16.
    fraction = distance * slope.to(tl.int16) + bias.to(tl.int16)
    exponent = fraction >> tl.full((), 11, tl.int16)
    bits = (tl.full((), 30, tl.int16) - exponent) << tl.full((), 10, tl.int16)
    return bits.to(tl.float16, bitcast=True)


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
def _lookup_body(codes, maximum, scale, seeds_ptr, output):
    # Index by the raw INT8 byte, avoiding a per-element bias before vgather.
    signed_codes = tl.arange(0, 256).to(tl.uint8).to(tl.int8, bitcast=True)
    exponents = old._nr64_exponent(signed_codes, maximum, scale)
    table = ((142 - exponents) << 23).to(tl.float32, bitcast=True).to(tl.float16)
    lane = tl.arange(0, 8192)

    # Each unvisited weight is at least one. A total of at least 2**24 yields
    # a zero UINT8 code even for the largest weight.
    first = old._nr64_load_weight(codes, table, 0)
    second = old._nr64_load_weight(codes, table, 8192)
    total = old._nr64_pair_sum(first, second)
    if total + 16384 >= (1 << 24):
        old._nr64_write_zeros(output, lane)
    else:
        third, subtotal2 = old._nr64_load_weight_and_sum(codes, table, 16384)
        total += subtotal2
        if total + 8192 >= (1 << 24):
            old._nr64_write_zeros(output, lane)
        else:
            fourth, subtotal3 = old._nr64_load_weight_and_sum(codes, table, 24576)
            complete = tl.minimum(total + subtotal3, 16777216.0).to(tl.int32)
            twice = old._nr64_twice_probability(complete, seeds_ptr)
            factor = (twice.to(tl.float32) * (1.0 / 65536.0)).to(tl.float16)
            base = old._nr64_rounding_base(twice)
            old._nr64_write_weight(output + lane, first, factor, base)
            old._nr64_write_weight(output + 8192 + lane, second, factor, base)
            old._nr64_write_weight(output + 16384 + lane, third, factor, base)
            old._nr64_write_weight(output + 24576 + lane, fourth, factor, base)


@triton.jit
def nr64_bound_dispatch(codes, scales, seeds, table, out):
    row = tl.program_id(0)
    row_codes = codes + row * 32768
    scale = tl.load(scales + row) * 1.4426950408889634
    if tl.load(row_codes) <= -112:
        old._nr64_resident_clipped(codes, scales, seeds, out)
    elif (scale >= 0.0) & (scale < float("inf")):
        raw = tle.load(row_codes + tl.arange(0, 32768), is_async=False)
        maximum = tl.max(raw, axis=0).to(tl.int32)
        if (scale >= 0.0625) & (scale < 0.5):
            slope, bias, cap, fit = fit_q11(table, scales + row)
        else:
            slope = tl.full((), 0, tl.int32)
            bias = tl.full((), 0, tl.int32)
            cap = tl.full((), 0, tl.int32)
            fit = tl.full((), False, tl.int1)
        if fit:
            _fixed_body(raw, maximum, slope, bias, cap, seeds, out + row * 32768)
        else:
            _lookup_body(raw, maximum, scale, seeds, out + row * 32768)
    else:
        old._nr64_fused_row(codes, scales, seeds, out, 32768, 8192, True)


def launch_nr64(logits, out):
    device = logits.codes.device
    nr64_bound_dispatch[(logits.scales.numel(), 1, 1)](
        logits.codes, logits.scales, old._nr64_seeds(device), plan_table(device), out,
        num_warps=4, multibuffer=False,
    )
