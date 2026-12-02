"""Reblock native BF16 cache pages into a stable logical INT8 NZ sidecar."""

import triton
import triton.language as tl

from c8_graph_kv import quantize


@triton.jit
def pack_logical_kv(key, value, key_scale, value_scale, key_cache, value_cache, table,
                    SOURCE_PAGE: tl.constexpr, C8_PAGE: tl.constexpr,
                    COLUMNS: tl.constexpr, ROWS: tl.constexpr):
    logical = tl.program_id(0)
    channel = tl.program_id(1)
    group = tl.program_id(2)
    physical = tl.load(table + logical).to(tl.int32)
    lanes = tl.arange(0, 32)
    rows = group * ROWS + tl.arange(0, ROWS)
    column = channel * 32 + lanes
    source = ((physical * SOURCE_PAGE + rows[:, None]) * COLUMNS) + column[None, :]
    token = logical * SOURCE_PAGE + rows
    dest = (((token // C8_PAGE * (COLUMNS // 32) + channel) * C8_PAGE
             + token % C8_PAGE) * 32)[:, None] + lanes[None, :]
    k = quantize(tl.load(key + source), tl.load(key_scale + column)[None, :])
    v = quantize(tl.load(value + source), tl.load(value_scale + column)[None, :])
    tl.store(key_cache + dest, k)
    tl.store(value_cache + dest, v)


@triton.jit
def update_logical_kv(key, value, key_scale, value_scale, key_cache, value_cache, native_slot,
                      PREFIX: tl.constexpr, SOURCE_PAGE: tl.constexpr, C8_PAGE: tl.constexpr,
                      COLUMNS: tl.constexpr, MAX_TOKENS: tl.constexpr):
    tile = tl.program_id(0)
    lane = tl.arange(0, 32)
    column = tile * 32 + lane
    physical_slot = tl.load(native_slot).to(tl.int32)
    token = PREFIX + physical_slot % SOURCE_PAGE
    dest = ((token // C8_PAGE * (COLUMNS // 32) + tile) * C8_PAGE + token % C8_PAGE) * 32 + lane
    valid = (physical_slot >= 0) & (token < MAX_TOKENS)
    tl.store(key_cache + dest, quantize(tl.load(key + column), tl.load(key_scale + column)), valid)
    tl.store(value_cache + dest, quantize(tl.load(value + column), tl.load(value_scale + column)), valid)


def pack_pages(pair, scales, packed, table, rows):
    _, source_page, heads, dim = pair[0].shape
    _, _, _, c8_page, _ = packed[0].shape
    pack_logical_kv[(table.numel(), heads * dim // 32, source_page // rows)](
        *pair, *scales, *packed, table, source_page, c8_page, heads * dim, rows, num_warps=4, multibuffer=False,
    )


def write_token(pair, scales, packed, slot, prefix, native_page):
    pool, heads, chunks, c8_page, _ = packed[0].shape
    assert prefix % native_page == 0
    update_logical_kv[(heads * chunks,)](
        *pair, *scales, *packed, slot, prefix, native_page, c8_page, heads * chunks * 32,
        pool * c8_page, num_warps=4, multibuffer=False,
    )



@triton.jit
def pack_logical_kv_flat(key, value, key_scale, value_scale, key_cache, value_cache, table,
                         SOURCE_PAGE: tl.constexpr, C8_PAGE: tl.constexpr,
                         COLUMNS: tl.constexpr, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    tiles: tl.constexpr = COLUMNS // 32
    row_groups: tl.constexpr = SOURCE_PAGE // ROWS
    block_tiles: tl.constexpr = tiles * row_groups
    logical = pid // block_tiles
    sub = pid % block_tiles
    channel = sub // row_groups
    physical = tl.load(table + logical).to(tl.int32)
    rows = sub % row_groups * ROWS + tl.arange(0, ROWS)
    lanes = tl.arange(0, 32)
    column = channel * 32 + lanes
    source = (physical * SOURCE_PAGE + rows[:, None]) * COLUMNS + column[None, :]
    pages_per_block: tl.constexpr = C8_PAGE // SOURCE_PAGE
    start = ((logical // pages_per_block * tiles + channel) * C8_PAGE
             + logical % pages_per_block * SOURCE_PAGE)
    dest = (start + rows[:, None]) * 32 + lanes[None, :]
    k = quantize(tl.load(key + source), tl.load(key_scale + column)[None, :])
    v = quantize(tl.load(value + source), tl.load(value_scale + column)[None, :])
    tl.store(key_cache + dest, k)
    tl.store(value_cache + dest, v)


def pack_pages_flat(pair, scales, packed, table, rows):
    _, source_page, heads, dim = pair[0].shape
    _, _, _, c8_page, _ = packed[0].shape
    assert c8_page % source_page == 0 and source_page % rows == 0
    grid = (table.numel() * heads * dim // 32 * (source_page // rows),)
    pack_logical_kv_flat[grid](
        *pair, *scales, *packed, table, source_page, c8_page, heads * dim, rows, num_warps=4, multibuffer=False,
    )
