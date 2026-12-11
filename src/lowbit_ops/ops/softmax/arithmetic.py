"""Shared row decoding, exponent and rounding formulas for Softmax."""
from functools import lru_cache
import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle
from lowbit_ops.quantization.kernel_utils import load_codes
from lowbit_ops.quantization.kernel_utils import unpack_int4_bytes


@lru_cache(maxsize=16)
def _nr64_seeds(device: torch.device) -> torch.Tensor:
    # Q30 reciprocals of the midpoints of 64 equal intervals over [1, 2).
    midpoints = range(129, 256, 2)
    rounded = [((1 << 38) + midpoint) // (2 * midpoint) for midpoint in midpoints]
    return torch.tensor(rounded, dtype=torch.int64, device=device)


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
def _weights(codes, maximum, scale, valid, ROUND_LOG2: tl.constexpr, LEGACY: tl.constexpr):
    distance = tl.maximum(maximum - codes.to(tl.int32), 0).to(tl.float32) * scale
    if ROUND_LOG2:
        exponent = _rounded_exponent(distance, LEGACY)
        weight = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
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
