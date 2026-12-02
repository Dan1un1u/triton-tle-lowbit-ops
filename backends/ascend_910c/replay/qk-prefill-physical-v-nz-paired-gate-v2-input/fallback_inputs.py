"""Prepare both fallback inputs in the same launch after device guard flags settle."""
import triton
import triton.language as tl

from quant_attention.attention_ascend import _query_address, _query_tile


@triton.jit
def pack_fallback_inputs(
    enabled, query_codes, query_scales, offsets, fallback_query, fallback_scales, value, table, fallback_value,
    SPAN: tl.constexpr, TILES: tl.constexpr, MAX_QUERY: tl.constexpr,
    TOKENS: tl.constexpr, HEADS: tl.constexpr,
    VP: tl.constexpr, VR: tl.constexpr, VH: tl.constexpr, PHYSICAL: tl.constexpr,
):
    worker, half = tl.program_id(0), tl.program_id(1)
    remaining = tl.load(enabled + worker).to(tl.uint32, bitcast=True)
    while remaining != 0:
        # The low set bit is a power of two and is represented exactly by FP32.
        lowest = remaining & (0 - remaining)
        power = lowest.to(tl.float32).to(tl.uint32, bitcast=True)
        local = (((power >> 23) & 255) - 127).to(tl.int32)
        logical = worker * SPAN + local
        group = logical // TILES
        tile = logical % TILES
        first, count, q0 = _query_tile(offsets, tile, group // (HEADS // 2), MAX_QUERY, TOKENS)
        rows = half * 64 + tl.arange(0, 64)
        columns = tl.arange(0, 128)
        source = _query_address(rows, first, q0, group, HEADS)
        live = q0 + rows // 2 < count
        codes = tl.load(query_codes + source[:, None] * 128 + columns[None, :],
                        live[:, None], other=0)
        dst_rows = logical * 128 + rows
        tl.store(fallback_query + dst_rows[:, None] * 128 + columns[None, :], codes)
        tl.store(fallback_scales + dst_rows, tl.load(query_scales + source, live, other=0.0))
        remaining &= remaining - 1

    any_rejected = tl.load(enabled + tl.arange(0, 32)) != 0
    if tl.max(any_rejected.to(tl.int32), axis=0) != 0:
        rows = tl.arange(0, 128)
        cols = tl.arange(0, 128)
        first = worker * 2 + half
        for tile in range(first, 512, 64):
            physical = tl.load(table + tile % 256)
            physical = tl.where((physical >= 0) & (physical < PHYSICAL), physical, 0)
            address = physical * VP + rows * VR + (tile // 256) * VH
            codes = tl.load(value + address[:, None] + cols[None, :])
            dst = (tile * 128 + rows[:, None]) * 128 + cols[None, :]
            tl.store(fallback_value + dst, codes.to(tl.float16))
