"""Generate grouped matmul tiles on device and merge token-major contributions."""
import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

BM = 128
BN = 256
BK = 128


@triton.jit
def tile_schedule(counts, starts, stops, experts, total,
                  EXPERTS: tl.constexpr, CAPACITY: tl.constexpr, TILE: tl.constexpr, BM: tl.constexpr):
    expert_ids = tl.arange(0, EXPERTS)
    count = tl.load(counts + expert_ids).to(tl.int32)
    nblocks = tl.cdiv(count, BM)
    block_end = tl.cumsum(nblocks, axis=0)
    row_end = tl.cumsum(count, axis=0)
    total_tiles = tl.sum(nblocks, axis=0)
    tile = tl.program_id(0) * TILE + tl.arange(0, TILE)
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
    if tl.program_id(0) == 0:
        tl.store(total, total_tiles)


def make_schedule(counts, rows):
    experts = counts.numel()
    capacity = triton.cdiv(rows, BM) + experts - 1
    starts = torch.empty(capacity, dtype=torch.int32, device=counts.device)
    stops = torch.empty_like(starts)
    owners = torch.empty_like(starts)
    total = torch.empty((), dtype=torch.int32, device=counts.device)
    tile_schedule[(triton.cdiv(capacity, 32),)](counts, starts, stops, owners, total, experts, capacity, 32, BM,
                                               num_warps=4, multibuffer=False)
    return starts, stops, owners, total


@triton.jit
def grouped_live(codes, weights, row_scales, channels, starts, stops, experts, total, logical_order, output,
                 K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 ORIGINAL_ORDER: tl.constexpr):
    column_tiles: tl.constexpr = N // BN
    k_tiles: tl.constexpr = K // BK
    total_tiles = tl.load(total)
    for job in range(tl.program_id(0), total_tiles * column_tiles, tl.num_programs(0)):
        tile = job // column_tiles
        column_block = job % column_tiles
        expert = tl.load(experts + tile)
        start = tl.load(starts + tile)
        end = tl.load(stops + tile)
        row = start + tl.arange(0, BM)
        column_in_block = tl.arange(0, BN)
        column = column_block * BN + column_in_block
        k_in_block = tl.arange(0, BK)
        live = row < end
        accum = tl.zeros((BM, BN), tl.int32)
        for step in range(k_tiles):
            k = step * BK + k_in_block
            left = tle.load(codes + row[:, None] * K + k[None, :],
                            live[:, None], other=0, is_async=True)
            base = ((expert * column_tiles + column_block) * k_tiles + step) * BN * BK
            offset = base + column_in_block[None, :] * BK + k_in_block[:, None]
            right = tle.load(weights + offset, is_async=True)
            accum = tl.dot(left, right, accum, out_dtype=tl.int32)
        row_scale = tl.load(row_scales + row, live, other=0)
        channel_scale = tl.load(channels + expert * N + column).to(tl.float32)
        result = accum.to(tl.float32) * row_scale[:, None] * channel_scale[None, :]
        if ORIGINAL_ORDER:
            dest = tl.load(logical_order + row, live, other=0).to(tl.int32)
        else:
            dest = row
        tl.store(output + dest[:, None] * N + column[None, :], result, live[:, None])


@triton.jit
def merge_token_order(sorted_output, probabilities, output,
                      N: tl.constexpr, TOP: tl.constexpr, TOK: tl.constexpr, COL: tl.constexpr):
    token = tl.program_id(0) * TOK + tl.arange(0, TOK)
    slot = tl.arange(0, TOP)
    column = tl.program_id(1) * COL + tl.arange(0, COL)
    flat = token[:, None] * TOP + slot[None, :]
    routing = tl.load(probabilities + flat).to(tl.float32)
    values = tl.load(sorted_output + flat[:, :, None] * N + column[None, None, :]).to(tl.float32)
    reduced = tl.sum(values * routing[:, :, None], axis=1)
    tl.store(output + token[:, None] * N + column[None, :], reduced)
