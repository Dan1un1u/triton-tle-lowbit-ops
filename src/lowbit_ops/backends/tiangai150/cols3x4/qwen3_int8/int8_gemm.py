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
    weight_ptrs = w_ptr + cols[:, None] * k + depth[None, :]
    full: tl.constexpr = k == block_k and n % block_n == 0
    if full:
        a = tl.load(a_ptr + depth).to(tl.int32)
        weight = tl.load(weight_ptrs).to(tl.int32)
        channel_scale = tl.load(sw_ptr + cols).to(tl.float32)
    else:
        a = tl.load(a_ptr + depth, depth < k, other=0).to(tl.int32)
        weight = tl.load(weight_ptrs, (cols[:, None] < n) & (depth[None, :] < k), other=0).to(tl.int32)
        channel_scale = tl.load(sw_ptr + cols, cols < n, other=0).to(tl.float32)
    product = tl.sum(a[None, :] * weight, axis=1).to(tl.float32)
    row_scale = tl.load(sa_ptr).to(tl.float32)
    tl.store(output_ptr + cols, product * row_scale * channel_scale, None if full else cols < n)


@triton.jit
def _corex_dot4(weights, activation):
    return tl.inline_asm_elementwise(
        "ml_dot4_add_i32_i8 $0, $1, $2, 0",
        constraints="=r,r,r", args=[weights, activation], dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def _scaled_int8_gemv_dot4(a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, k: tl.constexpr, block_n: tl.constexpr):
    cols = tl.program_id(0) * block_n + tl.arange(0, block_n)
    words = tl.arange(0, k // 4)
    a = tl.load(a_ptr.to(tl.pointer_type(tl.int32)) + words)
    w = tl.load(w_ptr.to(tl.pointer_type(tl.int32)) + cols[:, None] * (k // 4) + words[None, :])
    partials = _corex_dot4(w, a[None, :])
    product = tl.sum(partials, axis=1).to(tl.float32)
    row_scale = tl.load(sa_ptr).to(tl.float32)
    channel_scale = tl.load(sw_ptr + cols).to(tl.float32)
    tl.store(output_ptr + cols, product * row_scale * channel_scale)


@cache
def _cuda_backend(device: torch.device) -> str:
    with torch.cuda.device(device):
        return triton.runtime.driver.active.get_current_target().backend


@cache
def _is_t150(device: torch.device) -> bool:
    return (device.type == "cuda" and _cuda_backend(device) == "corex"
            and torch.cuda.get_device_name(device) == "Iluvatar BI-V150")


def _can_use_corex_dot4(activation, weight):
    return (_is_t150(activation.device) and activation.data_ptr() % 4 == 0 and weight.data_ptr() % 4 == 0)


@triton.jit
def _scaled_gemm_tile(
    a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, program,
    m, n: tl.constexpr, k: tl.constexpr,
    am: tl.constexpr, ak: tl.constexpr, wn: tl.constexpr, wk: tl.constexpr,
    om: tl.constexpr, on: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
    full_tiles: tl.constexpr = False,
    peel_k_tail: tl.constexpr = False,
):
    column_tiles = tl.cdiv(n, block_n)
    first_row = program // column_tiles * block_m
    first_col = program % column_tiles * block_n
    rows = first_row + tl.arange(0, block_m)
    cols = first_col + tl.arange(0, block_n)
    acc = tl.zeros((block_m, block_n), tl.int32)

    if full_tiles:
        a_block = tl.make_block_ptr(a_ptr, (m, k), (am, ak), (first_row, 0), (block_m, block_k), (1, 0))
        w_block = tl.make_block_ptr(w_ptr, (k, n), (wk, wn), (0, first_col), (block_k, block_n), (0, 1))
        for _ in tl.range(k // block_k - peel_k_tail, loop_unroll_factor=1 if peel_k_tail else None):
            acc = tl.dot(tl.load(a_block), tl.load(w_block), acc, out_dtype=tl.int32)
            a_block = tl.advance(a_block, (0, block_k))
            w_block = tl.advance(w_block, (block_k, 0))
        if peel_k_tail:
            acc = tl.dot(tl.load(a_block), tl.load(w_block), acc, out_dtype=tl.int32)
        row_scale = tl.load(sa_ptr + rows).to(tl.float32)
        column_scale = tl.load(sw_ptr + cols).to(tl.float32)
        tl.store(output_ptr + rows[:, None] * om + cols[None, :] * on,
                 acc.to(tl.float32) * row_scale[:, None] * column_scale[None, :])
    else:
        reduction = tl.arange(0, block_k)
        for step in range(tl.cdiv(k, block_k)):
            depth = step * block_k + reduction
            a_offsets = a_ptr + rows[:, None] * am + depth[None, :] * ak
            w_offsets = w_ptr + depth[:, None] * wk + cols[None, :] * wn
            a = tle.load(a_offsets, mask=(rows[:, None] < m) & (depth[None, :] < k), other=0, is_async=True)
            w = tle.load(w_offsets, mask=(depth[:, None] < k) & (cols[None, :] < n), other=0, is_async=True)
            acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        row_scale = tl.load(sa_ptr + rows, mask=rows < m, other=0).to(tl.float32)
        column_scale = tl.load(sw_ptr + cols, mask=cols < n, other=0).to(tl.float32)
        result = acc.to(tl.float32) * row_scale[:, None] * column_scale[None, :]
        tl.store(output_ptr + rows[:, None] * om + cols[None, :] * on, result,
                 mask=(rows[:, None] < m) & (cols[None, :] < n))


@triton.jit
def _scaled_gemm(
    a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr,
    m: tl.constexpr, n: tl.constexpr, k: tl.constexpr,
    am: tl.constexpr, ak: tl.constexpr, wn: tl.constexpr, wk: tl.constexpr,
    om: tl.constexpr, on: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
    serial_tiles: tl.constexpr,
    full_tiles: tl.constexpr = False,
    peel_k_tail: tl.constexpr = False,
    group_m: tl.constexpr = 1,
):
    if full_tiles:
        tl.static_assert(m % block_m == 0 and n % block_n == 0 and k % block_k == 0)
    program = tl.program_id(0)
    if serial_tiles:
        tile_count = tl.cdiv(m, block_m) * tl.cdiv(n, block_n)
        for tile in range(program, tile_count, tl.num_programs(0)):
            _scaled_gemm_tile(
                a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, tile,
                m, n, k, am, ak, wn, wk, om, on, block_m, block_n, block_k, full_tiles, peel_k_tail,
            )
    else:
        if group_m > 1:
            row_tiles = tl.cdiv(m, block_m)
            column_tiles = tl.cdiv(n, block_n)
            group_tiles = group_m * column_tiles
            row_start = program // group_tiles * group_m
            rows_in_group = tl.minimum(group_m, row_tiles - row_start)
            rank = program % group_tiles
            row = row_start + rank % rows_in_group
            column = rank // rows_in_group
            program = row * column_tiles + column
        _scaled_gemm_tile(
            a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, program,
            m, n, k, am, ak, wn, wk, om, on, block_m, block_n, block_k, full_tiles, peel_k_tail,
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
        if m == 1 and (n, k) in ((2048, 384), (2048, 2048), (2560, 2048)):
            if k == 2048 and _can_use_corex_dot4(activation, weight):
                _scaled_int8_gemv_dot4[(n // 2,)](
                    activation, weight, activation_scale, weight_scale, out, k, 2,
                    num_warps=1, enable_fp_fusion=False,
                )
                return out
            if k == 384:
                block_n, warps = 16, 4
            else:
                block_n, warps = 2, 2 if n == 2048 else 1
            _scaled_int8_gemv[(triton.cdiv(n, block_n),)](
                activation, weight, activation_scale, weight_scale, out, n, k, block_n, triton.next_power_of_2(k),
                num_warps=warps,
            )
            return out
        if (m, n, k) == (8, 2048, 384):
            block_m, block_n, block_k = 16, 128, 128
            pipeline["num_stages"] = 1
        elif (m, n, k) == (2048, 2048, 384):
            block_m, block_n, block_k = 128, 128, 128
            pipeline["num_stages"] = 1
        elif m == 8192 and k == 2048 and n in (2048, 2560):
            block_m, block_n, block_k = 256, 256, 64
            # Run adjacent column tiles together for these row-major projection outputs.
            pipeline.update(num_stages=2, num_warps=16, full_tiles=True, group_m=1)
            if n == 2560 and output_dtype == torch.bfloat16 and _is_t150(activation.device):
                # Keep the final K tile outside the steady-state prefetch loop.
                pipeline["peel_k_tail"] = True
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
