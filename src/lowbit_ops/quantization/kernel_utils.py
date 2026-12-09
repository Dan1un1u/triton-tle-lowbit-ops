"""Triton-TLE primitives shared by the attention and softmax kernels."""

import triton
import triton.language as tl
from triton.experimental.tle import language as tle


def program_ranges(programs: int, on_npu: bool):
    """Yield offsets and sizes that fit a device kernel launch."""
    step = 65_535 if on_npu else max(programs, 1)
    for offset in range(0, programs, step):
        yield offset, min(step, programs - offset)


@triton.jit
def load_codes(ptr, row, col, mask, ROW_STRIDE: tl.constexpr, PACKED: tl.constexpr, ASYNC: tl.constexpr):
    if PACKED:
        packed = tle.load(ptr + row * ROW_STRIDE + col // 2, mask=mask, other=0, is_async=ASYNC)
        nibble = (packed.to(tl.int32) >> ((col % 2) * 4)) & 15
        return ((nibble ^ 8) - 8).to(tl.int8)
    else:
        return tle.load(ptr + row * ROW_STRIDE + col, mask=mask, other=0, is_async=ASYNC)


@triton.jit
def unpack_int4_bytes(packed):
    packed = packed.to(tl.int32)
    low = (((packed & 15) ^ 8) - 8).to(tl.int8)
    high = ((((packed >> 4) & 15) ^ 8) - 8).to(tl.int8)
    return tl.interleave(low, high)


@triton.jit
def load_packed_matrix(ptr, rows, valid_rows, WIDTH: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr,
                       DIRECT_NIBBLES: tl.constexpr):
    if DIRECT_NIBBLES:
        columns = tl.arange(0, BLOCK)
        valid = valid_rows[:, None] & (columns[None, :] < WIDTH)
        return load_codes(ptr, rows[:, None], columns[None, :], valid, STRIDE, True, True)

    byte = tl.arange(0, BLOCK // 2)
    packed = tle.load(ptr + rows[:, None] * STRIDE + byte[None, :],
                      mask=valid_rows[:, None] & (byte[None, :] < (WIDTH + 1) // 2), other=0, is_async=True)
    codes = unpack_int4_bytes(packed)
    return tl.where(tl.arange(0, BLOCK)[None, :] < WIDTH, codes, 0).to(tl.int8)


@triton.jit
def power_of_two(log_weight):
    """Compute a nonpositive integer power of two with an FP32 exponent field."""
    exponent = tl.maximum(log_weight, -126.0).to(tl.int32) + 127
    weight = (exponent << 23).to(tl.float32, bitcast=True)
    return tl.where(log_weight >= -126.0, weight, 0.0)


@triton.jit
def exp_weight(log_weight, LOG2_GRID: tl.constexpr):
    if LOG2_GRID:
        return power_of_two(log_weight)
    else:
        return tl.exp2(log_weight)
