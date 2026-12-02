"""Triton RMSNorm paths for the row-major Llama U8 boundary on Ascend.

A quantizes, reduces the stored U8 values, then normalizes and requantizes.
B computes the U8 values and square sums in one kernel, then uses A's finish.
C normalizes the FP32 residual and writes to the same U8 output grid.
"""

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle


@triton.jit
def _divide(numerator, denominator, PRECISE: tl.constexpr):
    if PRECISE:
        result = tl.div_rn(numerator, denominator)
    else:
        result = numerator / denominator
    return result


@triton.jit
def _inverse_rms(square_sum, eps, WIDTH: tl.constexpr, PRECISE: tl.constexpr):
    mean_square = _divide(square_sum, WIDTH * 1.0, PRECISE)
    if PRECISE:
        root = tl.sqrt_rn(mean_square + eps)
    else:
        root = tl.sqrt(mean_square + eps)
    return _divide(1.0, root, PRECISE)


@triton.jit
def _round_u8(affine):
    # Match clamp, add 0.5, truncate. The intermediate i32 avoids backend-
    # dependent direct conversion from f32 to an eight-bit integer.
    clipped = tl.minimum(tl.maximum(affine, 0.0), 255.0)
    return (clipped + 0.5).to(tl.int32)


@triton.jit
def _load_residual(Row, OFFSET: tl.constexpr, TILE: tl.constexpr):
    cols = OFFSET + tl.arange(0, TILE)
    tile = tle.dsa.alloc([1, TILE], tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(Row + cols[None, :], tile, [1, TILE])
    return tl.reshape(tle.dsa.to_tensor(tile, writable=False), (TILE,))


@triton.jit
def _pack_chunk(X, Shadow, reciprocal, zero, OFFSET: tl.constexpr, TILE: tl.constexpr):
    residual = _load_residual(X, OFFSET, TILE)
    codes = _round_u8(residual * reciprocal + zero)
    tl.store(Shadow + OFFSET + tl.arange(0, TILE), codes.to(tl.uint8))
    return codes


@triton.jit
def _packed_square_sum(first, second, zero):
    left = first.to(tl.int32) - zero
    right = second.to(tl.int32) - zero
    return tl.sum(left * left, axis=0) + tl.sum(right * right, axis=0)


@triton.jit
def _pack_residual(
    X, Shadow, SquareSum, scale, zero,
    WIDTH: tl.constexpr, WITH_SUM: tl.constexpr, PRECISE: tl.constexpr,
):
    row = tl.program_id(0)
    index = row * WIDTH
    reciprocal = _divide(1.0, scale, PRECISE)
    # TLE copies are unmasked. Exact 2048 + 1024 tiles never read into the next row.
    first = _pack_chunk(X + index, Shadow + index, reciprocal, zero, 0, 2048)
    second = _pack_chunk(X + index, Shadow + index, reciprocal, zero, 2048, 1024)
    if WITH_SUM:
        tl.store(SquareSum + row, _packed_square_sum(first, second, zero))


@triton.jit
def _sum_packed(Shadow, SquareSum, zero, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    base = Shadow + row * WIDTH
    first = tl.load(base + tl.arange(0, 2048))
    second = tl.load(base + 2048 + tl.arange(0, 1024))
    tl.store(SquareSum + row, _packed_square_sum(first, second, zero))


@triton.jit
def _finish_u8(
    Shadow, SquareSum, Gamma, Output, input_scale, input_zero, output_scale,
    output_zero, eps, WIDTH: tl.constexpr, BLOCK: tl.constexpr, PRECISE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    index = row * WIDTH + cols
    codes = tl.load(Shadow + index, mask=valid, other=0).to(tl.int32)
    centered = (codes - input_zero).to(tl.float32)
    gamma = tl.load(Gamma + cols, mask=valid, other=0.0).to(tl.float32)

    square_sum = tl.load(SquareSum + row).to(tl.float32)
    real_square_sum = (square_sum * input_scale) * input_scale
    inverse = _inverse_rms(real_square_sum, eps, WIDTH, PRECISE)
    coefficient = _divide(input_scale * inverse, output_scale, PRECISE)
    result = _round_u8((centered * gamma) * coefficient + output_zero)
    tl.store(Output + index, result.to(tl.uint8), mask=valid)


@triton.jit
def _write_fp32_chunk(
    residual, Gamma, Output, inverse, output_scale, output_zero,
    OFFSET: tl.constexpr, TILE: tl.constexpr, PRECISE: tl.constexpr,
):
    cols = OFFSET + tl.arange(0, TILE)
    gamma = tl.load(Gamma + cols).to(tl.float32)
    normalized = (residual * inverse) * gamma
    affine = _divide(normalized, output_scale, PRECISE) + output_zero
    tl.store(Output + cols, _round_u8(affine).to(tl.uint8))


@triton.jit
def _finish_fp32(
    X, Gamma, Output, output_scale, output_zero, eps,
    WIDTH: tl.constexpr, PRECISE: tl.constexpr,
):
    row = tl.program_id(0)
    index = row * WIDTH
    first = _load_residual(X + index, 0, 2048)
    second = _load_residual(X + index, 2048, 1024)
    square_sum = tl.sum(first * first, axis=0) + tl.sum(second * second, axis=0)
    inverse = _inverse_rms(square_sum, eps, WIDTH, PRECISE)
    _write_fp32_chunk(first, Gamma, Output + index, inverse, output_scale, output_zero, 0, 2048, PRECISE)
    _write_fp32_chunk(second, Gamma, Output + index, inverse, output_scale, output_zero, 2048, 1024, PRECISE)


def launch(
    x, gamma, input_scale, input_zero, output_scale, output_zero, eps, scheme,
    *, shadow=None, square_sum=None, output, enable_fp_fusion=False, precise_math=False,
):
    """Enqueue kernels using preallocated tensors and return ``output``.

    x is contiguous f32 [M, 3072], gamma is contiguous f16 [3072], and
    output is contiguous u8 [M, 3072]. A/B also require u8 shadow [M, 3072]
    and i32 square_sum [M]. All tensors must share the same device.
    """
    scheme = scheme.upper()
    rows, width = x.shape
    if width != 3072:
        raise ValueError("This implementation uses a 3072-element RMSNorm row.")
    grid = (rows,)
    block = triton.next_power_of_2(width)
    options = {"enable_fp_fusion": enable_fp_fusion}

    if scheme == "C":
        _finish_fp32[grid](
            x, gamma, output, output_scale, output_zero, eps,
            width, precise_math, **options,
        )
        return output
    if scheme not in {"A", "B"}:
        raise ValueError(f"Unknown RMSNorm scheme {scheme!r}. Choose A, B or C.")
    if shadow is None or square_sum is None:
        raise ValueError("RMSNorm A and B require preallocated shadow and square_sum.")

    _pack_residual[grid](
        x, shadow, square_sum, input_scale, input_zero,
        width, scheme == "B", precise_math, **options,
    )
    if scheme == "A":
        _sum_packed[grid](shadow, square_sum, input_zero, width, **options)
    _finish_u8[grid](
        shadow, square_sum, gamma, output, input_scale, input_zero,
        output_scale, output_zero, eps, width, block, precise_math, **options,
    )
    return output


def run(
    x, gamma, input_scale, input_zero, output_scale, output_zero, eps, scheme,
    *, enable_fp_fusion=False, precise_math=False,
):
    """Allocate workspace for an untimed call and return the quantized output."""
    output = torch.empty_like(x, dtype=torch.uint8)
    shadow = square_sum = None
    if scheme.upper() in {"A", "B"}:
        shadow = torch.empty_like(x, dtype=torch.uint8)
        square_sum = torch.empty(x.shape[0], device=x.device, dtype=torch.int32)
    return launch(
        x, gamma, input_scale, input_zero, output_scale, output_zero, eps, scheme,
        shadow=shadow, square_sum=square_sum, output=output,
        enable_fp_fusion=enable_fp_fusion, precise_math=precise_math,
    )
