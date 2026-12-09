"""Initialize the accumulation buffer in the same launch as GEMM metadata."""
import torch
import triton
import triton.language as tl

from metadata_kernels import _routed_scale, _tile_schedule


@triton.jit
def prepare_and_clear(counts, probs, order, scales, starts, stops, owners, total, folded, ids, output,
                      EXPERTS: tl.constexpr, CAPACITY: tl.constexpr, BLOCK_M: tl.constexpr,
                      PLAN_TILE: tl.constexpr, PLAN_PROGRAMS: tl.constexpr,
                      ROWS: tl.constexpr, ROUTE_TILE: tl.constexpr, BANK: tl.constexpr, BANKS: tl.constexpr,
                      OUTPUT_SIZE: tl.constexpr, CLEAR_TILE: tl.constexpr, REBASE: tl.constexpr):
    pid = tl.program_id(0)
    lanes = tl.arange(0, CLEAR_TILE)
    for block in range(pid, tl.cdiv(OUTPUT_SIZE, CLEAR_TILE), tl.num_programs(0)):
        values = block * CLEAR_TILE + lanes
        tl.store(output + values, 0.0, values < OUTPUT_SIZE)

    if pid < PLAN_PROGRAMS:
        _tile_schedule(pid, counts, starts, stops, owners, total, EXPERTS, CAPACITY, PLAN_TILE, BLOCK_M)
    else:
        _routed_scale(pid - PLAN_PROGRAMS, probs, order, scales, folded, ids, ROWS, ROUTE_TILE, BANK, BANKS, REBASE)


def initialize(counts, probs, order, scales, block_m, output, clear_tile, scale_rebase=1.0):
    rows = probs.numel()
    assert rows == order.numel() == scales.numel() and probs.shape[1] == 8
    assert output.dtype == torch.float32 and output.is_contiguous()
    experts = counts.numel()
    capacity = triton.cdiv(rows, block_m) + experts - 1
    starts = torch.empty(capacity, dtype=torch.int32, device=counts.device)
    stops = torch.empty_like(starts)
    owners = torch.empty_like(starts)
    total = torch.empty((), dtype=torch.int32, device=counts.device)
    folded = torch.empty_like(scales)
    ids = torch.empty(triton.cdiv(rows, 8) * 8, dtype=torch.int32, device=counts.device)
    plan_tile, route_tile, bank = 32, 1024, 16384
    plan_programs = triton.cdiv(capacity, plan_tile)
    grid = (plan_programs + triton.cdiv(rows, route_tile),)
    prepare_and_clear[grid](
        counts, probs, order, scales, starts, stops, owners, total, folded, ids, output,
        experts, capacity, block_m, plan_tile, plan_programs, rows, route_tile, bank, triton.cdiv(rows, bank),
        output.numel(), clear_tile, scale_rebase, num_warps=4, multibuffer=False,
    )
    return folded, ids, (starts, stops, owners, total)
