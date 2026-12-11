"""NPU kernels for W8A8 GEMM."""

import triton
import triton.language as tl
from triton.experimental.tle import language as tle


@triton.jit
def _scaled_gemm_tile(
    a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, program,
    m, n: tl.constexpr, k: tl.constexpr,
    am: tl.constexpr, ak: tl.constexpr, wn: tl.constexpr, wk: tl.constexpr,
    om: tl.constexpr, on: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
    full_tiles: tl.constexpr = False,
    peel_k_tail: tl.constexpr = False,
    a_desc=None, w_desc=None,
):
    column_tiles = tl.cdiv(n, block_n)
    first_row = program // column_tiles * block_m
    first_col = program % column_tiles * block_n
    rows = first_row + tl.arange(0, block_m)
    cols = first_col + tl.arange(0, block_n)
    acc = tl.zeros((block_m, block_n), tl.int32)

    if full_tiles:
        if a_desc is not None:
            for depth in range(0, k, block_k):
                a = a_desc.load([first_row, depth])
                w = w_desc.load([first_col, depth])
                acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
        else:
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
        result = acc.to(tl.float32) * row_scale[:, None] * column_scale[None, :]
        tl.store(output_ptr + rows[:, None] * om + cols[None, :] * on, result)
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
    a_desc=None, w_desc=None,
):
    if full_tiles:
        tl.static_assert(m % block_m == 0 and n % block_n == 0 and k % block_k == 0)
    program = tl.program_id(0)
    if serial_tiles:
        tile_count = tl.cdiv(m, block_m) * tl.cdiv(n, block_n)
        for tile in range(program, tile_count, tl.num_programs(0)):
            _scaled_gemm_tile(
                a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, tile,
                m, n, k, am, ak, wn, wk, om, on, block_m, block_n, block_k, full_tiles, peel_k_tail, a_desc, w_desc,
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
            m, n, k, am, ak, wn, wk, om, on, block_m, block_n, block_k, full_tiles, peel_k_tail, a_desc, w_desc,
        )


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


@triton.jit
def _indexed_expert_gemm(
    activation, weight, activation_scale, weight_scale, expert_ids, output,
    share_activation: tl.constexpr, n: tl.constexpr, k: tl.constexpr,
    we: tl.constexpr, wn: tl.constexpr, wk: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
):
    route = tl.program_id(1)
    expert = tl.load(expert_ids + route)
    row = 0 if share_activation else route
    _scaled_gemm_tile(
        activation + row * k, weight + expert * we, activation_scale + row,
        weight_scale + expert * n, output + route * n, tl.program_id(0),
        1, n, k, k, 1, wn, wk, n, 1, block_m, block_n, block_k,
    )


def launch_dense(activation, weight, activation_scale, weight_scale, out):
    m, k = activation.shape
    n = weight.shape[0]
    # Serial tiles preserve the validated 910C output ordering.
    _scaled_gemm[(1, 1, 1)](
        activation, weight, activation_scale, weight_scale, out,
        m, n, k, *activation.stride(), *weight.stride(), *out.stride(),
        32, 32, 64, True,
    )
    return out


def launch_grouped(activation, weight, activation_scale, weight_scale, offsets, out, block_shape, num_stages):
    m, k = activation.shape
    experts, n, _ = weight.shape
    ends, tile_ends = offsets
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


def launch_indexed(activation, weight, activation_scale, weight_scale, expert_ids, out):
    m, k = activation.shape
    n = weight.shape[1]
    routes = expert_ids.numel()
    block_m, block_n, block_k = 32, 32, 64
    _indexed_expert_gemm[(triton.cdiv(n, block_n), routes)](
        activation, weight, activation_scale, weight_scale, expert_ids, out,
        m == 1, n, k, *weight.stride(), block_m, block_n, block_k,
    )
    return out
