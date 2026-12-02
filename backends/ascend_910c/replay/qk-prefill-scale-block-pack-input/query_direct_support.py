"""Pack only Q scales for the fixed direct-load prefill."""
import triton
import triton.language as tl

from quant_attention.attention_ascend import _query_address, _query_tile


@triton.jit
def pack_query_scales(scales, offsets, packed,
                      TILES: tl.constexpr, MAX_QUERY: tl.constexpr, TOKENS: tl.constexpr, HEADS: tl.constexpr):
    block, group = tl.program_id(0), tl.program_id(1)
    first, count, q0 = _query_tile(offsets, block, group // (HEADS // 2), MAX_QUERY, TOKENS)
    rows = tl.arange(0, 128)
    source = _query_address(rows, first, q0, group, HEADS)
    scales = tl.load(scales + source, q0 + rows // 2 < count, other=0.0)
    tl.store(packed + (group * TILES + block) * 128 + rows, scales)
