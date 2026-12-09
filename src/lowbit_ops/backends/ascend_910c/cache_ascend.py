"""Group multiple K or V rows in each page-write program."""

import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from lowbit_ops.ops.attention.cache import _quantize_token_row, _round_and_clamp


@triton.jit
def quantize_write_tile(
    source, codes, scales, slots, head_scales,
    ROWS: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
    CAPACITY: tl.constexpr, PAGE: tl.constexpr,
    CODE_PAGE_STRIDE: tl.constexpr, SCALE_PAGE_STRIDE: tl.constexpr,
    TILE: tl.constexpr, FIXED_SCALE: tl.constexpr,
):
    tokens_per_tile: tl.constexpr = TILE // HEADS
    first_row = tl.program_id(0) * TILE
    first_token = first_row // HEADS
    first_slot = tl.load(slots + first_token)
    delta = tl.arange(0, tokens_per_tile)
    token_slots = tl.load(slots + first_token + delta,
                          mask=(first_token + delta) * HEADS < ROWS, other=-1)
    consecutive = tl.sum((token_slots == first_slot + delta).to(tl.int32), axis=0)
    if (first_row + TILE <= ROWS) & (first_slot >= 0) & (first_slot + tokens_per_tile <= CAPACITY) & (
        (first_slot % PAGE + tokens_per_tile <= PAGE) & (consecutive == tokens_per_tile)
    ):
        rows = first_row + tl.arange(0, TILE)
        token, head = rows // HEADS, rows % HEADS
        column = tl.arange(0, WIDTH)
        source_offset = token * TOKEN_STRIDE + head * HEAD_STRIDE
        values = tle.load(source + source_offset[:, None] + column[None, :],
                          is_async=False).to(tl.float32)
        if FIXED_SCALE:
            scale = tl.load(head_scales + head)
        else:
            maximum = tl.max(tl.abs(values), axis=1)
            scale = tl.where(maximum > 0, tl.div_rn(maximum, 127.0), 1.0)
        encoded = _round_and_clamp(values, scale[:, None], 127.0)
        page = first_slot.to(tl.int64) // PAGE
        row_in_page = (first_slot % PAGE) * HEADS
        code_offset = page * CODE_PAGE_STRIDE + row_in_page * WIDTH
        scale_offset = page * SCALE_PAGE_STRIDE + row_in_page
        tl.store(codes + code_offset + tl.arange(0, TILE * WIDTH), tl.reshape(encoded, (TILE * WIDTH,)))
        tl.store(scales + scale_offset + tl.arange(0, TILE), scale)
    else:
        for offset in range(TILE):
            row = first_row + offset
            if row < ROWS:
                token, head = row // HEADS, row % HEADS
                slot = tl.load(slots + token)
                _quantize_token_row(
                    source, codes, scales, token, head, slot, HEADS, WIDTH,
                    TOKEN_STRIDE, HEAD_STRIDE, WIDTH, CAPACITY, False, True, WIDTH,
                    PAGE, CODE_PAGE_STRIDE, SCALE_PAGE_STRIDE, True,
                    head_scales if FIXED_SCALE else None,
                )


def write_rows(source, output, slots, head_scales, *, tile):
    tokens, heads, width = source.shape
    pages, page_size = output.codes.shape[:2]
    rows = tokens * heads
    if rows == 0:
        return
    quantize_write_tile[(triton.cdiv(rows, tile), 1, 1)](
        source, output.codes, output.scales, slots,
        output.scales if head_scales is None else head_scales,
        rows, heads, width, source.stride(0), source.stride(1),
        pages * page_size, page_size, output.codes.stride(0),
        output.scales.stride(0), tile, head_scales is not None,
        num_warps=4, multibuffer=False,
    )
