"""Conversion and decode writes for a separate per-channel INT8 NZ KV cache."""
import triton
import triton.language as tl


@triton.jit
def quantize(value, scale):
    value = value.to(tl.float32)
    scale = scale.to(tl.float32)
    scaled = value / tl.where(scale != 0.0, scale, 1.0)
    lower = tl.floor(scaled)
    fraction = scaled - lower
    carry = (fraction > 0.5) | ((fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0))
    rounded = lower + carry.to(tl.float32)
    return tl.maximum(tl.minimum(rounded, 127.0), -127.0).to(tl.int8)


@triton.jit
def pack_c8_pages(key, value, key_scale, value_scale, key_cache, value_cache, table,
                  HEADS: tl.constexpr, DIM: tl.constexpr, PAGE: tl.constexpr, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    chunks: tl.constexpr = HEADS * DIM // 32
    chunks_per_page: tl.constexpr = chunks * (PAGE // ROWS)
    physical = tl.load(table + pid // chunks_per_page).to(tl.int32)
    sub = pid % chunks_per_page
    chunk = sub // (PAGE // ROWS)
    row = (sub % (PAGE // ROWS)) * ROWS + tl.arange(0, ROWS)
    lane = tl.arange(0, 32)
    column = chunk * 32 + lane
    src = (physical * PAGE + row[:, None]) * (HEADS * DIM) + column[None, :]
    dst = ((physical * chunks + chunk) * PAGE + row[:, None]) * 32 + lane[None, :]
    k = quantize(tl.load(key + src), tl.load(key_scale + column)[None, :])
    v = quantize(tl.load(value + src), tl.load(value_scale + column)[None, :])
    tl.store(key_cache + dst, k)
    tl.store(value_cache + dst, v)


@triton.jit
def write_c8_token(key, value, key_scale, value_scale, key_cache, value_cache, slot_ptr,
                   HEADS: tl.constexpr, DIM: tl.constexpr, PAGE: tl.constexpr, POOL: tl.constexpr):
    tile = tl.program_id(0)
    lane = tl.arange(0, 32)
    column = tile * 32 + lane
    slot = tl.load(slot_ptr).to(tl.int32)
    page, pos = slot // PAGE, slot % PAGE
    row = ((page * HEADS * (DIM // 32) + tile) * PAGE + pos) * 32
    address = tl.multiple_of(row, 32) + lane
    live = (slot >= 0) & (page < POOL)
    tl.store(key_cache + address, quantize(tl.load(key + column), tl.load(key_scale + column)), live)
    tl.store(value_cache + address, quantize(tl.load(value + column), tl.load(value_scale + column)), live)


def pack_pages(pair, scale, packed, table, rows=32):
    pool, page, heads, dim = pair[0].shape
    grid = (table.numel() * heads * (dim // 32) * (page // rows),)
    pack_c8_pages[grid](*pair, *scale, *packed, table, heads, dim, page, rows, num_warps=4, multibuffer=False)


def write_token(pair, scale, packed, slot):
    pool, heads, chunks, page, _ = packed[0].shape
    write_c8_token[(heads * chunks,)](
        *pair, *scale, *packed, slot, heads, chunks * 32, page, pool, num_warps=4, multibuffer=False
    )
