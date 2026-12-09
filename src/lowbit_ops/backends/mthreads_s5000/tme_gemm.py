import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle


@triton.jit
def _s5000_tme_tile(
    a_desc, w_desc, a_scales, w_scales, out, row0, col0, end, expert,
    n: tl.constexpr, k: tl.constexpr, block: tl.constexpr, out_desc=None,
    partial_rows: tl.constexpr = False,
):
    acc = tl.zeros((block, block), tl.int32)
    for k0 in range(0, k, block):
        a = a_desc.load([row0, k0])
        w = w_desc.load([expert * n + col0, k0])
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
    row, col = row0 + tl.arange(0, block), col0 + tl.arange(0, block)
    sa = tl.load(a_scales + row, row < end, 0).to(tl.float32)
    sw = tl.load(w_scales + expert * n + col).to(tl.float32)
    result = acc.to(tl.float32) * sa[:, None] * sw[None, :]
    if out_desc is not None and (not partial_rows or row0 + block <= end):
        out_desc.store([row0, col0], result.to(out.dtype.element_ty))
    else:
        tl.store(out + row[:, None] * n + col[None, :], result, row[:, None] < end)


@triton.jit
def _s5000_tme_gemm(
    a_desc, w_desc, a_scales, w_scales, out,
    m: tl.constexpr, n: tl.constexpr, k: tl.constexpr, block: tl.constexpr,
    group_rows: tl.constexpr, out_desc=None,
):
    row_tiles: tl.constexpr = m // block
    column_tiles: tl.constexpr = n // block
    group_tiles: tl.constexpr = group_rows * column_tiles
    tile = tl.program_id(0)
    first_row_tile = tile // group_tiles * group_rows
    active_rows = tl.minimum(group_rows, row_tiles - first_row_tile)
    tile_in_group = tile % group_tiles
    row0 = (first_row_tile + tile_in_group % active_rows) * block
    col0 = tile_in_group // active_rows * block
    _s5000_tme_tile(a_desc, w_desc, a_scales, w_scales, out, row0, col0, m, 0, n, k, block, out_desc)


@triton.jit
def _s5000_tme_grouped_gemm(
    a_desc, w_desc, a_scales, w_scales, out, ends, tile_ends,
    n: tl.constexpr, k: tl.constexpr, experts: tl.constexpr, block: tl.constexpr, out_desc=None,
):
    columns: tl.constexpr = n // block
    tile = tl.program_id(0) // columns
    col0 = tl.program_id(0) % columns * block
    tile_limits = tl.load(tile_ends + tl.arange(0, experts))
    expert = tl.sum((tile >= tile_limits).to(tl.int32), 0)
    if expert < experts:
        begin = tl.load(ends + expert - 1, expert > 0, 0)
        end = tl.load(ends + expert)
        tile_begin = tl.load(tile_ends + expert - 1, expert > 0, 0)
        row0 = begin + (tile - tile_begin) * block
        _s5000_tme_tile(
            a_desc, w_desc, a_scales, w_scales, out, row0, col0, end, expert, n, k, block,
            out_desc, partial_rows=True,
        )


def _launch_s5000_tme_gemm(activation, weight, activation_scale, weight_scale, out, offsets=None):
    from triton.tools.tensor_descriptor import TensorDescriptor
    from lowbit_ops.ops.gemm.kernels import _scaled_gemm

    m, k = activation.shape
    n = weight.shape[-2]
    experts = weight.shape[0] if offsets is not None else 1
    block = 128
    a_desc = TensorDescriptor(activation, [m, k], [k, 1], [block, block])
    w_desc = TensorDescriptor(weight, [experts * n, k], [k, 1], [block, block])
    aligned_bf16_output = out.dtype == torch.bfloat16 and out.data_ptr() % 16 == 0
    if offsets is None:
        if n == k == 2048 and out.dtype == torch.float16:
            # Use the common accumulator and only specialize the operand transfers.
            _scaled_gemm[(m // block * (n // block),)](
                activation, weight, activation_scale, weight_scale, out,
                m, n, k, *activation.stride(), *weight.stride(), *out.stride(),
                block, block, block, False, True, group_m=8, a_desc=a_desc, w_desc=w_desc,
                num_warps=16, num_stages=1, enable_fp_fusion=False,
            )
            return
        qkv = (n, k) == (5120, 2048)
        group_rows, warps = (4, 4) if qkv else (8, 16)
        out_desc = None
        if qkv and aligned_bf16_output and m % block == 0:
            out_desc = TensorDescriptor(out, [m, n], [n, 1], [block, block])
        _s5000_tme_gemm[(m // block * (n // block),)](
            a_desc, w_desc, activation_scale, weight_scale, out, m, n, k, block, group_rows,
            out_desc, num_warps=warps, num_stages=1,
        )
    else:
        tiles = triton.cdiv(m, block) + experts - 1
        out_desc = TensorDescriptor(out, [m, n], [n, 1], [block, block]) if aligned_bf16_output else None
        _s5000_tme_grouped_gemm[(tiles * (n // block),)](
            a_desc, w_desc, activation_scale, weight_scale, out, *offsets, n, k, experts, block, out_desc,
            num_warps=4, num_stages=1,
        )
