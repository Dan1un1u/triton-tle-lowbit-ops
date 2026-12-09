import torch
import triton
import triton.language as tl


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
