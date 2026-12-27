"""Post-RoPE S5000 quantizer with explicit FP32 quotient refinement.

Adapted from backends/mthreads_s5000/prefill_qkv.py. Same integer layout
and launch. This is for the isolated post-RoPE entry only, not vLLM's
already fused projection path. Finite model activations and normal scales.
"""

import torch
import triton
import triton.language as tl

from quant_attention.cache import _empty_token_rows


@triton.jit
def refined_div(value,scale):
    scale = tl.broadcast_to(scale, value.shape)
    inv = 1.0 / scale
    first = value * inv
    residue = tl.fma(-first, scale, value)
    return tl.fma(residue, inv, first)


@triton.jit
def _round_int8_rne(value,scale):
    a = refined_div(value,scale)
    s = tl.maximum(-127.0,tl.minimum(a,127.0))
    return ((s+12582912.0).to(tl.int32,bitcast=True)-0x4B400000).to(tl.int8)



@triton.jit
def _encode68(
    source, codes, scales, slots, tile,
    COUNT: tl.constexpr, HEADS: tl.constexpr, ROWS: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
    CAPACITY: tl.constexpr, CODE_PAGE: tl.constexpr, SCALE_PAGE: tl.constexpr,
    PAGED: tl.constexpr, TRANSPOSED: tl.constexpr, HEAD_MAJOR: tl.constexpr,
    CODE_HEAD_MAJOR: tl.constexpr = False,
):
    offsets = tl.arange(0, ROWS)
    columns = tl.arange(0, 128)
    if HEAD_MAJOR:
        token = tile // HEADS * ROWS + offsets
        head = tl.full((ROWS,), 0, tl.int32) + tile % HEADS
    else:
        row = tile * ROWS + offsets
        token = row // HEADS
        head = row % HEADS
    valid_token = token < COUNT

    if PAGED:
        slot = tl.load(slots + token, valid_token, -1).to(tl.int32)
        active = valid_token & (slot >= 0) & (slot < CAPACITY)
        page = slot // 64
        page_slot = slot % 64
        scale_offset = page * SCALE_PAGE + page_slot * HEADS + head
        if TRANSPOSED:
            code_offset = page * CODE_PAGE + head * 8192 + page_slot
        elif CODE_HEAD_MAJOR:
            code_offset = page * CODE_PAGE + (head * 64 + page_slot) * 128
        else:
            code_offset = page * CODE_PAGE + (page_slot * HEADS + head) * 128
    else:
        active = valid_token
        scale_offset = token * HEADS + head
        code_offset = scale_offset * 128

    src_offset = token * TOKEN_STRIDE + head * HEAD_STRIDE
    vals = tl.load(source + src_offset[:, None] + columns[None, :], active[:, None], 0).to(tl.float32)
    limit = tl.max(tl.abs(vals), axis=1)
    scale = tl.where(limit > 0, limit * (1.0 / 127.0), 1.0)
    quant = _round_int8_rne(vals, scale[:, None])
    dim_stride: tl.constexpr = 64 if TRANSPOSED else 1
    tl.store(codes + code_offset[:, None] + columns[None, :] * dim_stride, quant, active[:, None])
    tl.store(scales + scale_offset, scale, active)


@triton.jit
def _post_refine68(
    query, key, value, q_codes, q_scales, k_codes, k_scales, v_codes, v_scales, slots,
    COUNT: tl.constexpr, ROWS: tl.constexpr, Q_BLOCKS: tl.constexpr, K_BLOCKS: tl.constexpr,
    QT: tl.constexpr, QH: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
    VT: tl.constexpr, VH: tl.constexpr,
    CAPACITY: tl.constexpr, KP: tl.constexpr, KS: tl.constexpr, VP: tl.constexpr, VS: tl.constexpr,
    HEAD_MAJOR_V: tl.constexpr, KEY_HEAD_MAJOR: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile < Q_BLOCKS:
        _encode68(query, q_codes, q_scales, slots, tile,
                     COUNT, 32, ROWS, QT, QH, CAPACITY, 0, 0, False, False, False)
    elif tile < Q_BLOCKS + K_BLOCKS:
        _encode68(key, k_codes, k_scales, slots, tile - Q_BLOCKS,
                     COUNT, 4, ROWS, KT, KH, CAPACITY, KP, KS, True, False, False, KEY_HEAD_MAJOR)
    else:
        _encode68(value, v_codes, v_scales, slots, tile - Q_BLOCKS - K_BLOCKS,
                     COUNT, 4, ROWS, VT, VH, CAPACITY, VP, VS, True, True, HEAD_MAJOR_V)


def quantize_post(query, key, value, slots, k_pages, v_pages, rows=16, warps=4, head_major_v=True):
    if (
        query.shape[1:] != (32, 128) or key.shape[1:] != (4, 128) or value.shape != key.shape
        or query.shape[0] != key.shape[0]
        or slots.shape != (query.shape[0],) or slots.stride(0) != 1
        or k_pages.codes.shape[1:] != (64, 4, 128) or v_pages.codes.shape != k_pages.codes.shape
        or k_pages.bits != 8 or v_pages.bits != 8 or not k_pages.page_strided or not v_pages.page_strided
        or k_pages.page_transposed or not v_pages.page_transposed
        or any(t.stride(-1) != 1 or t.dtype != torch.bfloat16 for t in (query, key, value))
    ):
        return None
    out = _empty_token_rows(query, 8)
    count = query.shape[0]
    if count:
        q_blocks = triton.cdiv(count * 32, rows)
        k_blocks = triton.cdiv(count * 4, rows)
        v_blocks = triton.cdiv(count, rows) * 4 if head_major_v else k_blocks
        _post_refine68[(q_blocks + k_blocks + v_blocks,)](
            query, key, value, out.codes, out.scales,
            k_pages.codes, k_pages.scales, v_pages.codes, v_pages.scales, slots,
            count, rows, q_blocks, k_blocks,
            query.stride(0), query.stride(1), key.stride(0), key.stride(1), value.stride(0), value.stride(1),
            k_pages.codes.shape[0] * 64, k_pages.codes.stride(0), k_pages.scales.stride(0),
            v_pages.codes.stride(0), v_pages.scales.stride(0), head_major_v, k_pages.page_head_major,
            num_warps=warps,
        )
    return out
