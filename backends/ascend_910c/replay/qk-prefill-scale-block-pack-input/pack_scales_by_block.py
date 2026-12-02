"""Read contiguous Q scales and write an entire query block per program."""
import triton
import triton.language as tl

from quant_attention.attention_ascend import _query_tile


@triton.jit
def pack_scales_by_block(scales, offsets, packed,
                         TILES: tl.constexpr, MAX_QUERY: tl.constexpr, TOKENS: tl.constexpr, HEADS: tl.constexpr):
    block, batch = tl.program_id(0), tl.program_id(1)
    first, count, q0 = _query_tile(offsets, block, batch, MAX_QUERY, TOKENS)
    rows = tl.arange(0, 64)
    groups = tl.arange(0, HEADS // 2)
    lane = tl.arange(0, 2)
    source = (first + q0 + rows[:, None, None]) * HEADS + 2 * groups[None, :, None] + lane[None, None, :]
    tile = tl.load(scales + source, (q0 + rows[:, None, None]) < count, other=0.0)
    tile = tl.permute(tile, (1, 0, 2))
    group = batch * (HEADS // 2) + groups
    destinations = (group[:, None, None] * TILES + block) * 128 + 2 * rows[None, :, None] + lane[None, None, :]
    tl.store(packed + destinations, tile)


class BlockScaleLaunch:
    def __getitem__(self, grid):
        tiles, groups = grid
        assert groups % 8 == 0
        return pack_scales_by_block[(tiles, groups // 8)]
