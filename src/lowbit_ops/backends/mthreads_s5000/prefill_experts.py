"""Expert-indexed INT8 Prefill GEMMs for the fixed S5000 Qwen3 MoE shape."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from lowbit_ops.ops.gemm.kernels import expert_row_tiles
from .tme_gemm import _s5000_tme_tile


@triton.jit
def _build_expert_index(tile_ends, tile_experts, CAPACITY: tl.constexpr):
    expert = tl.program_id(0)
    start = tl.load(tile_ends + expert - 1, expert > 0, other=0)
    end = tl.load(tile_ends + expert)
    tile = start + tl.arange(0, CAPACITY)
    tl.store(tile_experts + tile, expert, tile < end)


@triton.jit
def _s5000_tme_grouped_gemm_indexed(
    a_desc, w_desc, a_scales, w_scales, out, out_desc, ends, tile_ends, tile_experts,
    N: tl.constexpr, K: tl.constexpr, EXPERTS: tl.constexpr,
):
    block: tl.constexpr = 128
    columns: tl.constexpr = N // block
    group: tl.constexpr = 4
    pid = tl.program_id(0)
    tile = pid // columns
    total = tl.load(tile_ends + EXPERTS - 1)
    expert = tl.load(tile_experts + tile, tile < total, other=EXPERTS)
    if expert < EXPERTS:
        begin = tl.load(ends + expert - 1, expert > 0, other=0)
        end = tl.load(ends + expert)
        first = tl.load(tile_ends + expert - 1, expert > 0, other=0)
        rank = pid - first * columns
        first_row = rank // (group * columns) * group
        active_rows = tl.minimum(tl.load(tile_ends + expert) - first - first_row, group)
        local = rank % (group * columns)
        row0 = begin + (first_row + local % active_rows) * block
        col0 = local // active_rows * block
        _s5000_tme_tile(
            a_desc, w_desc, a_scales, w_scales, out, row0, col0, end, expert,
            N, K, block, out_desc, partial_rows=True,
        )


def expert_plan(counts, rows, block=128):
    """Share the device tile-to-expert plan between Gate/Up and Down."""
    ends, tile_ends = expert_row_tiles(counts, block_m=block)
    tiles = triton.cdiv(rows, block) + counts.numel() - 1
    tile_experts = torch.empty((tiles,), device=counts.device, dtype=torch.int32)
    _build_expert_index[(counts.numel(),)](
        tile_ends, tile_experts, triton.next_power_of_2(triton.cdiv(rows,block)), num_warps=4,
    )
    return ends,tile_ends,tile_experts


def prefill_expert_projection(activation, weight, scales, weight_scales, plan, dtype):
    """Project INT8 expert rows with INT32 accumulation and the existing scales."""
    rows,k = activation.shape
    experts,n,_ = weight.shape
    out = torch.empty((rows,n),device=activation.device,dtype=dtype)
    block = 128
    a_desc = TensorDescriptor(activation,[rows,k],[k,1],[block,block])
    w_desc = TensorDescriptor(weight,[experts*n,k],[k,1],[block,block])
    out_desc = TensorDescriptor(out,[rows,n],[n,1],[block,block])
    tiles = plan[-1].numel()
    _s5000_tme_grouped_gemm_indexed[(tiles*(n//block),)](
        a_desc,w_desc,scales,weight_scales,out,out_desc,*plan,n,k,experts,num_warps=4,num_stages=1,
    )
    return out
