"""Page-parallel Qwen3 INT8 KV decode on one TianGai die."""

import math

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from lowbit_ops.ops.attention.kernels import _load_page_tile
from lowbit_ops.quantization.kernel_utils import load_codes
from lowbit_ops.backends.tiangai150.t150_prefill_attention import TransposedValuePages, _QUERY_LOADS, _is_t150, _matrix_load_resources


@triton.jit
def _decode_page_step(q, q_scale, k_ptr, v_ptr, ks_ptr, vs_ptr, table, page_index, group, length, active,
                      maximum, denominator, numerator, PAGES: tl.constexpr, TABLE_PAGES: tl.constexpr,
                      K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr, KS_STRIDE: tl.constexpr,
                      VS_STRIDE: tl.constexpr, HAS_HISTORY: tl.constexpr, MASK_PAGE: tl.constexpr,
                      TRANSPOSED: tl.constexpr, TRANSPOSE_PV: tl.constexpr):
    if MASK_PAGE:
        page = tl.load(table + page_index, page_index < TABLE_PAGES, -1)
    else:
        page = tl.load(table + page_index)
    present = (page >= 0) & (page < PAGES)
    safe_page = tl.where(present, page, 0).to(tl.int64)
    token = tl.arange(0, 128)
    key_valid = present & active & (page_index * 128 + token < length)
    k = _load_page_tile(k_ptr, safe_page * K_STRIDE + group * 128, 0, 128, 128, 256, 128, False)
    scale_row = token * 2 + group
    k_scale = tl.load(ks_ptr + safe_page * KS_STRIDE + scale_row, key_valid, 0.0)
    score = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
    score *= q_scale[:, None] * k_scale[None, :]
    score = tl.where(key_valid[None, :], score, -float("inf"))
    next_maximum = tl.max(score, axis=1)
    if HAS_HISTORY:
        next_maximum = tl.maximum(maximum, next_maximum)
    anchor = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
    exp_score = tl.exp2(score - anchor[:, None])
    next_denominator = tl.sum(exp_score, axis=1)

    v_offset = group * (16384 if TRANSPOSED else 128)
    v = _load_page_tile(v_ptr, safe_page * V_STRIDE + v_offset, 0, 128, 128, 256, 128, TRANSPOSED)
    if TRANSPOSE_PV:
        # FP16 represents each integer from 1024 through 1279 exactly.
        biased_codes = v.to(tl.uint8, bitcast=True).to(tl.uint16) ^ 128
        biased_values = (biased_codes | 0x6400).to(tl.uint16).to(tl.float16, bitcast=True)
        v = biased_values - tl.full((), 1152.0, tl.float16)
    v_scale = tl.load(vs_ptr + safe_page * VS_STRIDE + scale_row, key_valid, 0.0)
    weighted = (exp_score * v_scale[None, :]).to(tl.float16)
    if HAS_HISTORY:
        carry = tl.exp2(maximum - anchor)
        next_denominator += denominator * carry
        if TRANSPOSE_PV:
            next_numerator = tl.dot(tl.trans(v), tl.trans(weighted), numerator * carry[None, :],
                                    out_dtype=tl.float32)
        else:
            next_numerator = tl.dot(weighted, v.to(tl.float16), numerator * carry[:, None], out_dtype=tl.float32)
    else:
        if TRANSPOSE_PV:
            next_numerator = tl.dot(tl.trans(v), tl.trans(weighted), out_dtype=tl.float32)
        else:
            next_numerator = tl.dot(weighted, v.to(tl.float16), out_dtype=tl.float32)
    return next_maximum, next_denominator, next_numerator


@triton.jit
def _page_decode(q_ptr, k_ptr, v_ptr, qs_ptr, ks_ptr, vs_ptr, table, length, offsets,
                 partial, maxima, denominators, PAGES: tl.constexpr, TABLE_PAGES: tl.constexpr,
                 SPLITS: tl.constexpr, PAGES_PER_SPLIT: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
                 KS_STRIDE: tl.constexpr, VS_STRIDE: tl.constexpr, SCALE_LOG2: tl.constexpr,
                 QUERY_LOAD: tl.constexpr, TRANSPOSED: tl.constexpr, COMPACT_Q: tl.constexpr):
    split, group = tl.program_id(0), tl.program_id(1)
    active = (tl.load(offsets) == 0) & (tl.load(offsets + 1) == 1)
    seq_len = tl.load(length)
    HEADS_PER_TILE: tl.constexpr = 8 if COMPACT_Q else 16
    local_head = tl.arange(0, HEADS_PER_TILE)
    depth = tl.arange(0, 128)
    if COMPACT_Q:
        head = group * 8 + local_head
        head_valid = local_head < 8
        q = _load_page_tile(q_ptr, group * 8 * 128, 0, HEADS_PER_TILE, 128, 128, HEADS_PER_TILE, False)
        q_scale = tl.load(qs_ptr + head) * SCALE_LOG2
    elif QUERY_LOAD == 0:
        head = group * 8 + local_head
        head_valid = local_head < 8
        q = load_codes(q_ptr, head[:, None], depth[None, :], head_valid[:, None], 128, False, True)
        q_scale = tl.load(qs_ptr + head, head_valid, 0.0) * SCALE_LOG2
    else:
        head = local_head
        head_valid = head // 8 == group
        if QUERY_LOAD == 2:
            q = _load_page_tile(q_ptr, 0, 0, 16, 128, 128, 16, False)
        else:
            q = tle.load(q_ptr + head[:, None] * 128 + depth[None, :], is_async=True)
        q_scale = tl.load(qs_ptr + head) * SCALE_LOG2
    maximum = tl.full((HEADS_PER_TILE,), -float("inf"), tl.float32)
    denominator = tl.zeros((HEADS_PER_TILE,), tl.float32)
    numerator = tl.zeros((128, HEADS_PER_TILE) if COMPACT_Q else (HEADS_PER_TILE, 128), tl.float32)
    if COMPACT_Q:
        # Reuse the same page loop body for both pages in the compact-query tile.
        for part in tl.range(PAGES_PER_SPLIT, num_stages=1, loop_unroll_factor=1):
            page_index = split * PAGES_PER_SPLIT + part
            maximum, denominator, numerator = _decode_page_step(
                q, q_scale, k_ptr, v_ptr, ks_ptr, vs_ptr, table, page_index, group, seq_len, active,
                maximum, denominator, numerator, PAGES, TABLE_PAGES, K_STRIDE, V_STRIDE, KS_STRIDE, VS_STRIDE,
                True, TABLE_PAGES % PAGES_PER_SPLIT != 0, TRANSPOSED, True,
            )
    else:
        for part in tl.static_range(PAGES_PER_SPLIT):
            page_index = split * PAGES_PER_SPLIT + part
            maximum, denominator, numerator = _decode_page_step(
                q, q_scale, k_ptr, v_ptr, ks_ptr, vs_ptr, table, page_index, group, seq_len, active,
                maximum, denominator, numerator, PAGES, TABLE_PAGES, K_STRIDE, V_STRIDE, KS_STRIDE, VS_STRIDE,
                part > 0, TABLE_PAGES % PAGES_PER_SPLIT != 0, TRANSPOSED, False,
            )
    row = head * SPLITS + split
    tl.store(maxima + row, maximum, head_valid)
    tl.store(denominators + row, denominator, head_valid)
    tl.store(partial + row[:, None] * 128 + depth[None, :],
             tl.trans(numerator) if COMPACT_Q else numerator, head_valid[:, None])


@triton.jit
def _merge_decode(partial, maxima, denominators, out, SPLITS: tl.constexpr,
                  SPLIT_BLOCK: tl.constexpr, WIDTH_TILE: tl.constexpr):
    split = tl.arange(0, SPLIT_BLOCK)
    head = tl.program_id(0)
    dim = tl.program_id(1) * WIDTH_TILE + tl.arange(0, WIDTH_TILE)
    row = head * SPLITS + split
    local_max = tl.load(maxima + row, split < SPLITS, -float("inf"))
    maximum = tl.max(local_max, axis=0)
    anchor = tl.where(maximum == -float("inf"), 0.0, maximum)
    weight = tl.exp2(local_max - anchor)
    local_sum = tl.load(denominators + row, split < SPLITS, 0.0)
    denominator = tl.maximum(tl.sum(weight * local_sum, axis=0), 1.0)
    values = tl.load(partial + row[:, None] * 128 + dim[None, :], split[:, None] < SPLITS, 0.0)
    output = tl.sum(values * weight[:, None], axis=0) / denominator
    tl.store(out + head * 128 + dim, output)


def decode_attention(q, k, v, table, lengths, offsets, *, scale, out, pages_per_split=1,
                     query_load="masked", resources=None):
    """Consume a one-token query and device-resident lengths and page indices."""
    transposed = isinstance(v, TransposedValuePages)
    v_strides = (1, 16384, 128) if transposed else (256, 128, 1)
    if (
        not _is_t150(q.codes.device) or q.codes.shape != (1, 16, 128) or not q.codes.is_contiguous()
        or q.bits != 8 or k.bits != 8 or v.bits != 8
        or k.codes.shape != v.codes.shape or k.codes.shape[1:] != (128, 2, 128) or not k.codes.size(0)
        or k.codes.stride()[1:] != (256, 128, 1) or v.codes.stride()[1:] != v_strides
        or k.scales.stride()[1:] != (2, 1) or v.scales.stride()[1:] != (2, 1)
        or table.ndim != 2 or table.size(0) != 1 or not 256 <= table.size(1) <= 258 or table.stride(1) != 1
        or lengths.shape != (1,) or offsets.shape != (2,) or not offsets.is_contiguous()
        or out.shape != q.codes.shape or not out.is_contiguous() or out.dtype not in (torch.float16, torch.bfloat16)
        or any(t.device != q.codes.device for t in (k.codes, v.codes, table, lengths, offsets, out))
    ):
        return None
    if pages_per_split not in (1, 2, 4):
        raise ValueError("the TianGai decode kernel supports one, two, or four pages per split")
    splits = triton.cdiv(table.size(1), pages_per_split)
    partial = torch.empty((16, splits, 128), dtype=torch.float32, device=out.device)
    maxima = torch.empty((16, splits), dtype=torch.float32, device=out.device)
    denominators = torch.empty_like(maxima)
    compact_q = transposed and query_load == "packed" and pages_per_split == 2
    page_kernel = _page_decode[(splits, 2)](
        q.codes, k.codes, v.codes, q.scales, k.scales, v.scales, table, lengths, offsets,
        partial, maxima, denominators, k.codes.size(0), table.size(1), splits, pages_per_split,
        k.codes.stride(0), v.codes.stride(0),
        k.scales.stride(0), v.scales.stride(0), scale * math.log2(math.e), _QUERY_LOADS[query_load], transposed, compact_q,
        num_warps=2 if compact_q else 4, num_stages=1,
    )
    if resources is not None and "pages" not in resources:
        resources["pages"] = _matrix_load_resources(page_kernel)
    _merge_decode[(16, 8)](partial, maxima, denominators, out, splits, triton.next_power_of_2(splits), 16,
                          num_warps=4)
    return out
