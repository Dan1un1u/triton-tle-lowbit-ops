"""Co-schedule the two independent grouped GEMM metadata operations."""
import torch
import triton
import triton.language as tl


@triton.jit
def _tile_schedule(pid, counts, starts, stops, experts, total,
                  EXPERTS: tl.constexpr, CAPACITY: tl.constexpr, TILE: tl.constexpr, BM: tl.constexpr):
    expert_ids = tl.arange(0, EXPERTS)
    count = tl.load(counts + expert_ids).to(tl.int32)
    nblocks = tl.cdiv(count, BM)
    block_end = tl.cumsum(nblocks, axis=0)
    row_end = tl.cumsum(count, axis=0)
    total_tiles = tl.sum(nblocks, axis=0)
    tile = pid * TILE + tl.arange(0, TILE)
    owner = tl.sum((tile[:, None] >= block_end[None, :]).to(tl.int32), axis=1)
    valid = (tile < total_tiles) & (tile < CAPACITY)
    owner = tl.minimum(owner, EXPERTS - 1)
    # Each row offset in this workload is exactly representable in FP32.
    last = tl.gather(row_end.to(tl.float32), owner, axis=0).to(tl.int32)
    rows = tl.gather(count.to(tl.float32), owner, axis=0).to(tl.int32)
    end_block = tl.gather(block_end.to(tl.float32), owner, axis=0).to(tl.int32)
    block_count = tl.gather(nblocks.to(tl.float32), owner, axis=0).to(tl.int32)
    start = last - rows + (tile - end_block + block_count) * BM
    tl.store(starts + tile, start, valid)
    tl.store(stops + tile, last, valid)
    tl.store(experts + tile, owner, valid)
    if pid == 0:
        tl.store(total, total_tiles)


@triton.jit
def _routed_scale(pid, probs, order, original, folded, ids, M: tl.constexpr, TILE: tl.constexpr,
                 BANK: tl.constexpr, BANKS: tl.constexpr, REBASE: tl.constexpr=1.0):
    row = pid * TILE + tl.arange(0, TILE)
    live = row < M
    assignment = tl.load(order + row, live, other=0).to(tl.int32)
    value = tl.full((TILE,), 0, tl.bfloat16)
    lane = tl.arange(0, BANK)
    for bank in tl.static_range(BANKS):
        first = bank * BANK
        source = tl.load(probs + first + lane, first + lane < M, other=0)
        offset = assignment - first
        selected = tl.gather(source, tl.minimum(tl.maximum(offset, 0), BANK - 1), axis=0)
        value = tl.where((offset >= 0) & (offset < BANK), selected, value)
    scale = tl.load(original + row, live, other=0.0)
    tl.store(folded + row, scale * value.to(tl.float32) * REBASE, live)
    tl.store(ids + row, assignment // 8, live)


@triton.jit
def prepare_gemm_metadata(counts, probs, order, scales, starts, stops, owners, total, folded, ids,
                          EXPERTS: tl.constexpr, CAPACITY: tl.constexpr, BLOCK_M: tl.constexpr,
                          PLAN_TILE: tl.constexpr, PLAN_PROGRAMS: tl.constexpr,
                          ROWS: tl.constexpr, ROUTE_TILE: tl.constexpr,
                          BANK: tl.constexpr, BANKS: tl.constexpr):
    pid = tl.program_id(0)
    if pid < PLAN_PROGRAMS:
        _tile_schedule(pid, counts, starts, stops, owners, total, EXPERTS, CAPACITY, PLAN_TILE, BLOCK_M)
    else:
        _routed_scale(pid - PLAN_PROGRAMS, probs, order, scales, folded, ids, ROWS, ROUTE_TILE, BANK, BANKS)


def prepare_with_plan(counts, probs, order, scales, block_m):
    rows = probs.numel()
    assert rows == order.numel() == scales.numel() and probs.shape[1] == 8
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
    prepare_gemm_metadata[grid](
        counts, probs, order, scales, starts, stops, owners, total, folded, ids,
        experts, capacity, block_m, plan_tile, plan_programs, rows, route_tile, bank, triton.cdiv(rows, bank),
        num_warps=4, multibuffer=False,
    )
    return folded, ids, (starts, stops, owners, total)
