"""Triton-TLE GEMM for signed INT8 inputs with row and channel scales."""

from functools import cache

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle


@triton.jit
def _scaled_int8_gemv(a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr,
                      n: tl.constexpr, k: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr):
    cols = tl.program_id(0) * block_n + tl.arange(0, block_n)
    depth = tl.arange(0, block_k)
    a = tl.load(a_ptr + depth, depth < k, other=0).to(tl.int32)
    weight = tl.load(w_ptr + cols[:, None] * k + depth[None, :],
                     (cols[:, None] < n) & (depth[None, :] < k), other=0).to(tl.int32)
    product = tl.sum(a[None, :] * weight, axis=1).to(tl.float32)
    row_scale = tl.load(sa_ptr).to(tl.float32)
    channel_scale = tl.load(sw_ptr + cols, cols < n, other=0).to(tl.float32)
    tl.store(output_ptr + cols, product * row_scale * channel_scale, cols < n)


@cache
def _cuda_backend(device: torch.device) -> str:
    with torch.cuda.device(device):
        return triton.runtime.driver.active.get_current_target().backend


@triton.jit
def _scaled_gemm_tile(
    a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, program,
    m, n: tl.constexpr, k: tl.constexpr,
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
    pipeline = {}
    if (activation.device.type == "cuda" and activation.is_contiguous() and weight.is_contiguous()
            and out.is_contiguous() and _cuda_backend(activation.device) == "corex"):
        if (m, n, k) == (1, 2048, 384):
            _scaled_int8_gemv[(triton.cdiv(n, 16),)](
                activation, weight, activation_scale, weight_scale, out, n, k, 16, triton.next_power_of_2(k),
            )
            return out
        if (m, n, k) == (8, 2048, 384):
            block_m, block_n, block_k = 16, 128, 128
            pipeline["num_stages"] = 1
        elif (m, n, k) in ((2048, 2048, 384), (8192, 2048, 2048), (8192, 2560, 2048)):
            block_m, block_n, block_k = 128, 128, 128
            pipeline["num_stages"] = 1
    tiles = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    # Parallel programs produced intermittent output corruption on the 910C stack.
    serial_tiles = activation.device.type == "npu"
    grid = (1 if serial_tiles else tiles, 1, 1)
    _scaled_gemm[grid](
        activation, weight, activation_scale, weight_scale, out,
        m, n, k, *activation.stride(), *weight.stride(), *out.stride(),
        block_m, block_n, block_k, serial_tiles, **pipeline,
    )
    return out


@triton.jit
def _expert_ends(counts_ptr, ends_ptr, tile_ends_ptr, experts: tl.constexpr,
                 block: tl.constexpr, block_m: tl.constexpr):
    expert = tl.arange(0, block)
    counts = tl.load(counts_ptr + expert, expert < experts, 0)
    tl.store(ends_ptr + expert, tl.cumsum(counts, 0), expert < experts)
    tl.store(tile_ends_ptr + expert, tl.cumsum(tl.cdiv(counts, block_m), 0), expert < experts)


@triton.jit
def _grouped_scaled_gemm(
    a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, ends_ptr, tile_ends_ptr,
    n: tl.constexpr, k: tl.constexpr, experts: tl.constexpr, expert_block: tl.constexpr,
    we: tl.constexpr, wn: tl.constexpr, wk: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
):
    columns = tl.cdiv(n, block_n)
    tile = tl.program_id(0) // columns
    candidates = tl.arange(0, expert_block)
    ends = tl.load(tile_ends_ptr + candidates, candidates < experts, 0)
    expert = tl.sum(((candidates < experts) & (tile >= ends)).to(tl.int32), 0)
    if expert < experts:
        start = tl.load(ends_ptr + expert - 1, expert > 0, 0)
        stop = tl.load(ends_ptr + expert)
        first_tile = tl.load(tile_ends_ptr + expert - 1, expert > 0, 0)
        program = (tile - first_tile) * columns + tl.program_id(0) % columns
        _scaled_gemm_tile(
            a_ptr + start * k, w_ptr + expert * we, sa_ptr + start,
            sw_ptr + expert * n, output_ptr + start * n, program,
            stop - start, n, k, k, 1, wn, wk, n, 1, block_m, block_n, block_k,
        )


def expert_row_tiles(counts: torch.Tensor, *, block_m: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Build on-device row and tile offsets for activations sorted by expert."""
    if counts.ndim != 1 or not counts.numel() or counts.dtype != torch.int32 or not counts.is_contiguous():
        raise ValueError("expert counts must be contiguous INT32 [E]")
    offsets = torch.empty((2, counts.numel()), dtype=torch.int32, device=counts.device)
    ends, tile_ends = offsets.unbind()
    _expert_ends[(1,)](counts, ends, tile_ends, counts.numel(), triton.next_power_of_2(counts.numel()), block_m)
    return ends, tile_ends


def grouped_int8_gemm(activation, weight, activation_scale, weight_scale, offsets, *, output_dtype,
                      block_shape=(32, 32, 64), num_stages=None):
    """Calculate one signed INT8 GEMM per expert without copying counts to the host.

    The M rows are in expert order. Weights are [E,N,K] with arbitrary strides.
    Offsets use the same row tile as block_shape.
    """
    m, k = activation.shape
    experts, n, wk = weight.shape
    ends, tile_ends = offsets
    if (activation.dtype != torch.int8 or weight.dtype != torch.int8 or k != wk
            or not activation.is_contiguous() or not activation_scale.is_contiguous()
            or not weight_scale.is_contiguous() or activation_scale.numel() != m
            or weight_scale.numel() != experts * n or ends.numel() != experts or tile_ends.numel() != experts
            or output_dtype not in (torch.float16, torch.bfloat16)):
        raise ValueError("expected expert-sorted INT8 activations and weights with matching row and channel scales")
    out = torch.empty((m, n), device=activation.device, dtype=output_dtype)
    if m:
        block_m, block_n, block_k = block_shape
        pipeline = {} if num_stages is None else {"num_stages": num_stages}
        # Sum of per-expert ceilings is bounded by the ceiling of M plus E - 1.
        tiles = min(m, triton.cdiv(m, block_m) + experts - 1)
        _grouped_scaled_gemm[(tiles * triton.cdiv(n, block_n),)](
            activation, weight, activation_scale, weight_scale, out, ends, tile_ends,
            n, k, experts, triton.next_power_of_2(experts), *weight.stride(), block_m, block_n, block_k,
            **pipeline,
        )
    return out
