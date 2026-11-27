"""Triton-TLE Linear with packed W4 weights and affine U8 activations."""

import math

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle


@triton.jit
def _w4a8_linear(
    activation_ptr, weight_ptr, scale_ptr, weight_sum_ptr, output_ptr,
    activation_scale, zero_point,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_col_tiles = tl.cdiv(N, BLOCK_N)
    rows = (pid // num_col_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid % num_col_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    depth_lanes = tl.arange(0, BLOCK_K)
    byte_lanes = tl.arange(0, BLOCK_K // 2)
    packed_k = tl.cdiv(K, 2)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)

    for step in range(tl.cdiv(K, BLOCK_K)):
        depth = step * BLOCK_K + depth_lanes
        byte_index = step * (BLOCK_K // 2) + byte_lanes
        a_u8 = tle.load(
            activation_ptr + rows[:, None] * K + depth[None, :],
            mask=(rows[:, None] < M) & (depth[None, :] < K),
            other=128,
            is_async=True,
        )
        a_s8 = (a_u8.to(tl.int16) - 128).to(tl.int8)
        packed = tle.load(
            weight_ptr + cols[:, None] * packed_k + byte_index[None, :],
            mask=(cols[:, None] < N) & (byte_index[None, :] < packed_k),
            other=0,
            is_async=True,
        ).to(tl.int16)
        even = (((packed & 15) ^ 8) - 8).to(tl.int8)
        odd = (((packed >> 4) ^ 8) - 8).to(tl.int8)
        weight = tl.reshape(tl.join(even, odd), (BLOCK_N, BLOCK_K)).T
        acc = tl.dot(a_s8, weight, acc, out_dtype=tl.int32)

    weight_sum = tl.load(weight_sum_ptr + cols, cols < N, other=0)
    acc -= (zero_point - 128) * weight_sum[None, :]
    scale = tl.load(scale_ptr + cols, cols < N, other=0)
    output = acc.to(tl.float32) * (activation_scale * scale[None, :])
    tl.store(
        output_ptr + rows[:, None] * N + cols[None, :],
        output,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


def w4a8_linear(
    activation,
    packed_weight,
    weight_scales,
    weight_sums,
    activation_scale,
    zero_point,
    *,
    output_dtype=torch.float32,
):
    """Project row-major U8 [M, K] and packed INT4 [N, ceil(K/2)]."""
    if activation.ndim != 2 or activation.dtype != torch.uint8:
        raise ValueError("activation must be a U8 matrix [M, K]")
    m, k = activation.shape
    if packed_weight.ndim != 2 or packed_weight.dtype != torch.uint8:
        raise ValueError("packed_weight must be a U8 matrix [N, ceil(K/2)]")
    n, packed_k = packed_weight.shape
    if not n or not k or packed_k != triton.cdiv(k, 2):
        raise ValueError("packed weight shape does not match the activation depth")
    if k * 255 * 8 > torch.iinfo(torch.int32).max:
        raise ValueError("K exceeds the worst-case INT32 accumulator bound")
    if weight_scales.shape != (n,) or weight_scales.dtype != torch.float32:
        raise ValueError("weight_scales must be an FP32 vector [N]")
    if weight_sums.shape != (n,) or weight_sums.dtype != torch.int32:
        raise ValueError("weight_sums must be an INT32 vector [N]")
    if not isinstance(zero_point, int) or not 0 <= zero_point <= 255:
        raise ValueError("zero_point must be a U8 integer")
    if not math.isfinite(activation_scale) or activation_scale <= 0:
        raise ValueError("activation_scale must be positive and finite")
    if output_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("output_dtype must be FP32, FP16 or BF16")
    tensors = (activation, packed_weight, weight_scales, weight_sums)
    if any(x.device != activation.device or not x.is_contiguous() for x in tensors):
        raise ValueError("all inputs must be contiguous and on the same device")

    output = torch.empty((m, n), device=activation.device, dtype=output_dtype)
    if m:
        if activation.device.type == "npu":
            # Limit the unified-buffer footprint of the packed-weight unpacking.
            block_m, block_n, block_k = 16, 32, 32
        else:
            block_m, block_n, block_k = 32, 32, 64
        grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
        _w4a8_linear[grid](
            activation, packed_weight, weight_scales, weight_sums, output,
            activation_scale, zero_point, m, n, k, block_m, block_n, block_k,
        )
    return output
