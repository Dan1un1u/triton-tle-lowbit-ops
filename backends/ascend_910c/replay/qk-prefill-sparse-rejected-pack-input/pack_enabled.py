"""Pack Q only for a worker span that contains a rejected query tile."""
import triton
import triton.language as tl

from quant_attention.attention_ascend import _query_address, _query_tile


@triton.jit
def pack_enabled_groups(
    enabled, query_codes, query_scales, offsets, fallback_query, fallback_scales,
    SPAN: tl.constexpr, TILES: tl.constexpr, MAX_QUERY: tl.constexpr,
    TOKENS: tl.constexpr, HEADS: tl.constexpr,
):
    worker, half = tl.program_id(0), tl.program_id(1)
    workers_per_head: tl.constexpr = TILES // SPAN
    group = worker // workers_per_head
    tile = worker % workers_per_head * SPAN
    first, count, q_begin = _query_tile(offsets, tile, group // (HEADS // 2), MAX_QUERY, TOKENS)
    iterations = tl.where(tl.load(enabled + worker) != 0, SPAN, 0)
    rows = half * 64 + tl.arange(0, 64)
    columns = tl.arange(0, 128)
    for local in range(iterations):
        q0 = q_begin + local * 64
        logical = worker * SPAN + local
        source = _query_address(rows, first, q0, group, HEADS)
        live = q0 + rows // 2 < count
        codes = tl.load(query_codes + source[:, None] * 128 + columns[None, :],
                        live[:, None], other=0)
        dst_rows = logical * 128 + rows
        tl.store(fallback_query + dst_rows[:, None] * 128 + columns[None, :], codes)
        tl.store(fallback_scales + dst_rows, tl.load(query_scales + source, live, other=0.0))
