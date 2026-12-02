"""Write the fixed-request C8 cache from the layer's ready BF16 K/V."""

import torch
import triton
import triton.language as tl

from c8_graph_kv import quantize

INPUT_TOKENS = 32768


@triton.jit
def write_c8_prefill_from_qkv(
    key, value, key_scale, value_scale, key_cache, value_cache,
    KS0: tl.constexpr, KS1: tl.constexpr, VS0: tl.constexpr, VS1: tl.constexpr,
    PAGE: tl.constexpr, DIM: tl.constexpr, HEADS: tl.constexpr, ROWS: tl.constexpr,
    OUTPUT_PAGE: tl.constexpr, WRITE_K: tl.constexpr,
):
    blocks_per_page: tl.constexpr = PAGE // ROWS
    groups: tl.constexpr = HEADS * DIM // 32
    pid = tl.program_id(0)
    channels = pid % groups
    block = pid // groups
    page = block // blocks_per_page
    rows = block % blocks_per_page * ROWS + tl.arange(0, ROWS)
    token = page * PAGE + rows
    lane = tl.arange(0, 32)
    head = channels // (DIM // 32)
    column = channels % (DIM // 32) * 32 + lane
    scale_offset = head * DIM + column
    dst = (((page + OUTPUT_PAGE) * groups + channels) * PAGE + rows[:, None]) * 32 + lane[None, :]
    v = tl.load(value + (token[:, None] * VS0 + head * VS1) + column[None, :])
    if WRITE_K:
        k = tl.load(key + (token[:, None] * KS0 + head * KS1) + column[None, :])
        tl.store(key_cache + dst, quantize(k, tl.load(key_scale + scale_offset)[None, :]))
    tl.store(value_cache + dst, quantize(v, tl.load(value_scale + scale_offset)[None, :]))


def write_prefill(values, scales, packed, rows, begin=0, *, write_key=True):
    key, value = values
    pool, heads, chunks, page, lane = packed[0].shape
    dim = chunks * lane
    assert page == 512 and lane == 32 and begin >= 0 and begin % page == 0
    assert rows > 0 and rows & (rows - 1) == 0 and page % rows == 0
    tokens = key.shape[0]
    assert key.shape == value.shape == (tokens, heads, dim)
    assert tokens > 0 and tokens % page == 0 and begin + tokens <= INPUT_TOKENS
    assert key.dtype == value.dtype == torch.bfloat16
    assert key.stride(-1) == value.stride(-1) == 1
    assert (begin + tokens) // page <= pool
    write_c8_prefill_from_qkv[(tokens // rows * heads * chunks,)](
        *values, *scales, *packed, *key.stride()[:2], *value.stride()[:2],
        page, dim, heads, rows, begin // page, write_key, num_warps=4, multibuffer=False,
    )


def verify_prefill(state, values, native, meta, rows, native_pack, reference_codes, check_pytorch):
    table = meta.block_tables[0, :INPUT_TOKENS // native[0].shape[1]].contiguous()
    temp = tuple(torch.empty_like(cache) for cache in state.packed)
    native_pack(native, state.scales, temp, table, rows)
    checks = {}
    count = INPUT_TOKENS // state.page_size
    for i, role in enumerate(("key", "value")):
        assert state.packed[i][:count].equal(temp[i][:count]), role
        checks[role] = dict(same_as_pack=True, validated_tokens=INPUT_TOKENS)
        if not check_pytorch:
            continue
        source = values[i].cpu()
        scale = state.scales[i].cpu().float()
        expected = reference_codes(source, scale)
        actual = state.packed[i][:count].cpu().permute(0, 3, 1, 2, 4).contiguous().reshape_as(expected)
        diff = (actual.float() - expected.float()) * scale
        relative_l2 = float(diff.norm() / (expected.float() * scale).norm().clamp_min(1e-12))
        assert relative_l2 < .01, (role, relative_l2)
        checks[role].update(relative_l2=relative_l2, code_disagreements=int((actual != expected).sum()))
    return checks
