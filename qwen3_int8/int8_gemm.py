"""Triton-TLE GEMM for signed INT8 inputs with row and channel scales."""

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle


@triton.jit
def _scaled_gemm_tile(
    a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, program,
    m: tl.constexpr, n: tl.constexpr, k: tl.constexpr,
    am: tl.constexpr, ak: tl.constexpr, wn: tl.constexpr, wk: tl.constexpr,
    om: tl.constexpr, on: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
):
    column_tiles = tl.cdiv(n, block_n)
    rows = program // column_tiles * block_m + tl.arange(0, block_m)
    cols = program % column_tiles * block_n + tl.arange(0, block_n)
    reduction = tl.arange(0, block_k)
    acc = tl.zeros((block_m, block_n), tl.int32)

    for step in range(tl.cdiv(k, block_k)):
        depth = step * block_k + reduction
        a = tle.load(
            a_ptr + rows[:, None] * am + depth[None, :] * ak,
            mask=(rows[:, None] < m) & (depth[None, :] < k),
            other=0,
            is_async=True,
        )
        w = tle.load(
            w_ptr + depth[:, None] * wk + cols[None, :] * wn,
            mask=(depth[:, None] < k) & (cols[None, :] < n),
            other=0,
            is_async=True,
        )
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)

    row_scale = tl.load(sa_ptr + rows, mask=rows < m, other=0).to(tl.float32)
    column_scale = tl.load(sw_ptr + cols, mask=cols < n, other=0).to(tl.float32)
    result = acc.to(tl.float32) * row_scale[:, None] * column_scale[None, :]
    tl.store(
        output_ptr + rows[:, None] * om + cols[None, :] * on,
        result,
        mask=(rows[:, None] < m) & (cols[None, :] < n),
    )


@triton.jit
def _scaled_gemm(
    a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr,
    m: tl.constexpr, n: tl.constexpr, k: tl.constexpr,
    am: tl.constexpr, ak: tl.constexpr, wn: tl.constexpr, wk: tl.constexpr,
    om: tl.constexpr, on: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
    serial_tiles: tl.constexpr,
):
    program = tl.program_id(0)
    if serial_tiles:
        tile_count = tl.cdiv(m, block_m) * tl.cdiv(n, block_n)
        for tile in range(program, tile_count, tl.num_programs(0)):
            _scaled_gemm_tile(
                a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, tile,
                m, n, k, am, ak, wn, wk, om, on, block_m, block_n, block_k,
            )
    else:
        _scaled_gemm_tile(
            a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, program,
            m, n, k, am, ak, wn, wk, om, on, block_m, block_n, block_k,
        )


def scaled_int8_gemm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.float16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiply [M,K] by [N,K] transposed, then apply the W8A8 scales."""
    if activation.ndim != 2 or weight.ndim != 2:
        raise ValueError("activation and weight must have two dimensions")
    if activation.dtype != torch.int8 or weight.dtype != torch.int8:
        raise TypeError("activation and weight must have signed INT8 dtype")
    m, k = activation.shape
    n, weight_k = weight.shape
    if k != weight_k or k <= 0 or n <= 0:
        raise ValueError("activation and weight must share a positive K with positive N")
    for scale, size in ((activation_scale, m), (weight_scale, n)):
        if scale.shape not in ((size,), (size, 1)) or not scale.is_contiguous():
            raise ValueError("scales must be contiguous with one value per row or channel")
        if not scale.is_floating_point():
            raise TypeError("scales must have floating-point dtype")
    if output_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("output must be FP16 or BF16")
    if out is None:
        out = torch.empty((m, n), device=activation.device, dtype=output_dtype)
    elif out.shape != (m, n) or out.dtype != output_dtype:
        raise ValueError("output must match the requested shape and dtype")
    if any(tensor.device != activation.device for tensor in (weight, activation_scale, weight_scale, out)):
        raise ValueError("all inputs and the output must reside on the same device")
    if m == 0:
        return out

    block_m, block_n, block_k = 32, 32, 64
    tiles = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    # Parallel programs produced intermittent output corruption on the 910C stack.
    serial_tiles = activation.device.type == "npu"
    grid = (1 if serial_tiles else tiles, 1, 1)
    _scaled_gemm[grid](
        activation, weight, activation_scale, weight_scale, out,
        m, n, k, *activation.stride(), *weight.stride(), *out.stride(),
        block_m, block_n, block_k, serial_tiles,
    )
    return out
