"""Validate the fixed-anchor mass over every visible page of the fused tile."""
import triton
import triton.language as tl

from quant_attention.attention_ascend import _query_address, _query_tile


@triton.jit(do_not_specialize=["first_tile"])
def check_mass_output(
    den_out, prefix_flags, value_head_scales, table, lengths, offsets, first_tile, query_codes, fallback_query, query_scales, fallback_scales,
    TILES: tl.constexpr, WORKSPACE_TILES: tl.constexpr, MAX_QUERY: tl.constexpr, MAX_KEYS: tl.constexpr,
    TOKENS: tl.constexpr, HEADS: tl.constexpr, KV_HEADS: tl.constexpr, PHYSICAL: tl.constexpr,
    TABLE_STRIDE: tl.constexpr, TABLE_PAGES: tl.constexpr, TABLE_WIDTH: tl.constexpr,
    MASS_MIN: tl.constexpr, MASS_MAX: tl.constexpr, V_SCALE_LIMIT: tl.constexpr,
    numerator, output, WRITE_TOKENS: tl.constexpr,
):
    block, group = first_tile + tl.program_id(0), tl.program_id(1)
    groups: tl.constexpr = HEADS // 2
    batch = group // groups
    kv_head = (group % groups) * 2 // (HEADS // KV_HEADS)
    task = (group * TILES + block).to(tl.int64)
    first, count, q0 = _query_tile(offsets, block, batch, MAX_QUERY, TOKENS)
    value_scale = tl.load(value_head_scales + kv_head)
    usable_scale = (value_scale > 0.0) & (value_scale <= V_SCALE_LIMIT)
    den = tl.load(den_out + task * 128 + tl.arange(0, 128)).reshape((2, 64))
    usable_mass = (den >= MASS_MIN) & (den <= MASS_MAX)
    accepted = tl.min(usable_mass.to(tl.int32), axis=1) != 0
    if (tl.min(accepted.to(tl.int32), axis=0) == 0) & usable_scale:
        length = tl.minimum(tl.maximum(tl.load(lengths + batch), 0), MAX_KEYS)
        base = length - count
        pages = tl.where((q0 + 64 <= count) & (base >= 0), tl.cdiv(base + q0 + 64, 128), 0)
        index = tl.arange(0, TABLE_WIDTH)
        page = tl.load(table + batch * TABLE_STRIDE + index,
                       (index < TABLE_PAGES) & (index < pages), other=-1)
        has_key = tl.sum(((page >= 0) & (page < PHYSICAL)).to(tl.int32), axis=0) != 0
        accepted = accepted | ~has_key
    flags = (usable_scale & accepted).to(tl.int32)
    tl.store(prefix_flags + 2 * task + tl.arange(0, 2), flags)
    if (tl.min(flags, axis=0) == 0) & (q0 < count):
        cols = tl.arange(0, 128)
        for half in range(2):
            rows = half * 64 + tl.arange(0, 64)
            source = _query_address(rows, first, q0, group, HEADS)
            codes = tl.load(query_codes + source[:, None] * 128 + cols[None, :],
                            (q0 + rows // 2 < count)[:, None], other=0)
            destination = (task * 128 + rows[:, None]) * 128 + cols[None, :]
            tl.store(fallback_query + destination, codes)
            scales = tl.load(query_scales + source, q0 + rows // 2 < count, other=0.0)
            tl.store(fallback_scales + task * 128 + rows, scales)
    elif WRITE_TOKENS > 0:
        if q0 < count:
            d = tl.arange(0, 256)
            heads2 = tl.arange(0, 2)
            first_head = (group % groups) * 2
            for start in range(64 // WRITE_TOKENS):
                token = start * WRITE_TOKENS + tl.arange(0, WRITE_TOKENS)
                rows = task * 128 + token[:, None] * 2 + heads2[None, :]
                denom = tl.load(den_out + rows)
                inv = 1.0 / tl.where(denom > 0.0, denom, 1.0)
                inv *= value_scale
                src = (task * 128 + token * 2) * 128
                values = tl.load(numerator + src[:, None] + d[None, :]).reshape((WRITE_TOKENS, 2, 128))
                answer = (values * inv[:, :, None]).reshape((WRITE_TOKENS, 256))
                dst = ((first + q0 + token) * HEADS + first_head) * 128
                tl.store(output + dst[:, None] + d[None, :], answer, (q0 + token < count)[:, None])
