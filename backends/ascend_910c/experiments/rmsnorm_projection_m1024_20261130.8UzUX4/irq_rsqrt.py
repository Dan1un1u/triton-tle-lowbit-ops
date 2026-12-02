"""Fixed-point reciprocal RMS for 3072-channel affine U8 residuals.

For a centered-code square sum S, return sqrt(3072 / (S + E)) in Q16.
E = eps * 3072 / input_scale**2 is encoded in Q8 at launch time. Device
arithmetic is signed i32. The LUT has 256 Q15 seeds over [1, 2), followed
by one Q15 Newton step and exponent restoration.
"""

import math

import numpy as np

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None


WIDTH = 3072
MAX_SQUARE_SUM = WIDTH * 255**2
LUT_SIZE = 256


def encode_epsilon(eps, input_scale):
    """Encode E in signed i32 Q8, rounding to nearest with positive ties up."""
    eps, input_scale = float(eps), float(input_scale)
    if not (math.isfinite(eps) and eps > 0 and math.isfinite(input_scale) and input_scale > 0):
        raise ValueError("eps and input_scale must be positive and finite")
    scale_squared = input_scale * input_scale
    if not scale_squared or not math.isfinite(scale_squared):
        raise ValueError("input_scale squared must be representable")
    scaled = (eps * WIDTH / scale_squared) * 256
    if not (0.5 <= scaled < (1 << 31) - 0.5):
        raise ValueError("eps * 3072 / input_scale² must be representable as positive signed Q8")
    return math.floor(scaled + 0.5)


def make_lut():
    """Build the int32 table once on the host and copy it to the device."""
    midpoints = 1 + (np.arange(LUT_SIZE, dtype=np.float64) + 0.5) / LUT_SIZE
    return np.floor((1 << 15) / np.sqrt(midpoints) + 0.5).astype(np.int32)


def reciprocal_rms_q16_reference(square_sum, eps_term_q8, lut=None):
    """CPU reference for the integer operations. Returns int32 Q16 codes."""
    summed = np.asarray(square_sum, dtype=np.int64)
    eps_term_q8 = int(eps_term_q8)
    if np.any(summed < 0) or np.any(summed > MAX_SQUARE_SUM):
        raise ValueError("square_sum exceeds the 3072-channel centered U8 range")
    if not 1 <= eps_term_q8 < (1 << 31):
        raise ValueError("eps_term_q8 must be positive signed i32")
    if lut is None:
        lut = make_lut()

    # The host uses i64 to keep the full Q8 denominator while deriving the
    # exponent. The device avoids overflow by splitting its integer/fraction.
    denominator_q8 = (summed << 8) + eps_term_q8
    exponent_q8 = np.asarray(
        [int(value).bit_length() - 1 for value in denominator_q8.flat], dtype=np.int64,
    ).reshape(denominator_q8.shape)
    shift = 15 - exponent_q8
    mantissa = np.where(
        shift >= 0,
        denominator_q8 << np.maximum(shift, 0),
        denominator_q8 >> np.maximum(-shift, 0),
    )
    seed = np.asarray(lut, dtype=np.int64)[(mantissa - 32768) >> 7]
    seed_squared = (seed * seed + 16384) >> 15
    product = (mantissa * seed_squared + 16384) >> 15
    correction = (98304 - product + 1) >> 1
    refined = (seed * correction + 16384) >> 15

    exponent = exponent_q8 - 8
    multiplier = np.where((exponent & 1) == 0, 56756, 40132)
    shift = 9 + (exponent >> 1)
    return ((refined * multiplier + (1 << (shift - 1))) >> shift).astype(np.int32)


if triton is not None:
    @triton.jit
    def _floor_log2(value):
        exponent = value & 0
        for stage in tl.static_range(5):
            shift = 16 >> stage
            higher = value >= (1 << shift)
            value = tl.where(higher, value >> shift, value)
            exponent = exponent + tl.where(higher, shift, 0)
        return exponent


    @triton.jit
    def _shift_left_signed(value, shift):
        # Negative shift means a right shift. Both evaluated branches have
        # nonnegative shift counts even when the requested shift is dynamic.
        left = value << tl.maximum(shift, 0)
        right = value >> tl.maximum(-shift, 0)
        return tl.where(shift >= 0, left, right)


    @triton.jit
    def reciprocal_rms_q16(square_sum, eps_term_q8, Lut):
        """Return i32 Q16 reciprocal RMS, given i32 S and Q8 epsilon."""
        whole = square_sum + (eps_term_q8 >> 8)
        fraction = eps_term_q8 & 255
        is_fraction = whole == 0
        leading_value = tl.where(is_fraction, fraction, whole)
        exponent = _floor_log2(leading_value) - tl.where(is_fraction, 8, 0)

        shift = 15 - exponent
        mantissa = _shift_left_signed(whole, shift) + _shift_left_signed(fraction, shift - 8)
        seed = tl.load(Lut + ((mantissa - 32768) >> 7)).to(tl.int32)

        # y <- y * (3 - mantissa * y²) / 2. Each large product is followed
        # by a rounded shift so all intermediates fit in signed i32.
        seed_squared = (seed * seed + 16384) >> 15
        product = (mantissa * seed_squared + 16384) >> 15
        correction = (98304 - product + 1) >> 1
        refined = (seed * correction + 16384) >> 15

        # The constants are round(sqrt(3072) * 2^10) and
        # round(sqrt(1536) * 2^10). Signed arithmetic shift rounds a negative
        # odd exponent down, and the odd multiplier accounts for sqrt(2).
        multiplier = tl.where((exponent & 1) == 0, 56756, 40132)
        shift = 9 + (exponent >> 1)
        return (refined * multiplier + (1 << (shift - 1))) >> shift
else:
    reciprocal_rms_q16 = None
