"""INT8 QK and FP16 PV for batch-one long Decode on BW1000."""

import math

import torch
import triton
import triton.language as tl

from lowbit_ops.ops.attention.kernels import _merge_attention


@triton.jit
def _read_page(
    query, query_scale, K, V, KS, VS, page, kv_head, valid, dim,
    K_PAGE_STRIDE: tl.constexpr, V_PAGE_STRIDE: tl.constexpr,
    KS_PAGE_STRIDE: tl.constexpr, VS_PAGE_STRIDE: tl.constexpr, FULL: tl.constexpr,
):
    slot = tl.arange(0, 64) * 4 + kv_head
    index = slot[:, None] * 128 + dim[None, :]
    if FULL:
        key = tl.load(K + page * K_PAGE_STRIDE + index)
        ks = tl.load(KS + page * KS_PAGE_STRIDE + slot)
    else:
        key = tl.load(K + page * K_PAGE_STRIDE + index, valid[:, None], other=0)
        ks = tl.load(KS + page * KS_PAGE_STRIDE + slot, valid, other=0.0)
    scores = tl.dot(query, tl.trans(key), out_dtype=tl.int32).to(tl.float32)
    scores *= query_scale[:, None] * ks[None, :]
    if not FULL:
        scores = tl.where(valid[None, :], scores, -float("inf"))
    maximum = tl.max(scores, axis=1)
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    p = tl.exp2(scores - shift[:, None])
    mass = tl.sum(p, axis=1)
    if FULL:
        value = tl.load(V + page * V_PAGE_STRIDE + index)
        vs = tl.load(VS + page * VS_PAGE_STRIDE + slot)
    else:
        value = tl.load(V + page * V_PAGE_STRIDE + index, valid[:, None], other=0)
        vs = tl.load(VS + page * VS_PAGE_STRIDE + slot, valid, other=0.0)
    weights = (p * vs[None, :]).to(tl.float16)
    numerator = tl.dot(weights, value.to(tl.float16), out_dtype=tl.float32)
    return numerator, maximum, mass


@triton.jit
def _decode_one_page(
    Q, K, V, QS, KS, VS, Table, Length, Partial, Maxima, Mass,
    PAGES: tl.constexpr, KEYS: tl.constexpr, SPLITS: tl.constexpr,
    SCALE: tl.constexpr, K_PAGE_STRIDE: tl.constexpr, V_PAGE_STRIDE: tl.constexpr,
    KS_PAGE_STRIDE: tl.constexpr, VS_PAGE_STRIDE: tl.constexpr, FAST_PAGE: tl.constexpr,
):
    split = tl.program_id(0)
    kv_head = tl.program_id(1)
    q_head = tl.arange(0, 16)
    dim = tl.arange(0, 128)
    q_row = kv_head * 8 + q_head
    query = tl.load(Q + q_row[:, None] * 128 + dim[None, :], q_head[:, None] < 8, other=0)
    query_scale = tl.load(QS + q_row, q_head < 8, other=0) * SCALE
    length = tl.minimum(tl.load(Length), KEYS)
    page = tl.load(Table + split)
    valid_page = (page >= 0) & (page < PAGES)
    page = tl.where(valid_page, page, 0).to(tl.int64)
    valid = valid_page & (split * 64 + tl.arange(0, 64) < length)
    if FAST_PAGE and valid_page and (split + 1) * 64 <= length:
        numerator, maximum, mass = _read_page(
            query, query_scale, K, V, KS, VS, page, kv_head, valid, dim,
            K_PAGE_STRIDE, V_PAGE_STRIDE, KS_PAGE_STRIDE, VS_PAGE_STRIDE, True,
        )
    else:
        numerator, maximum, mass = _read_page(
            query, query_scale, K, V, KS, VS, page, kv_head, valid, dim,
            K_PAGE_STRIDE, V_PAGE_STRIDE, KS_PAGE_STRIDE, VS_PAGE_STRIDE, False,
        )
    row = q_row * SPLITS + split
    tl.store(Partial + row[:, None] * 128 + dim[None, :], numerator, q_head[:, None] < 8)
    tl.store(Maxima + row, maximum, q_head < 8)
    tl.store(Mass + row, mass, q_head < 8)


@triton.jit
def _merge_columns(Partial, Maxima, Mass, Out,
                   SPLITS: tl.constexpr, SPLIT_TILE: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLS + tl.arange(0, COLS)
    split = tl.arange(0, SPLIT_TILE)
    offset = row * SPLITS + split
    maxima = tl.load(Maxima + offset, split < SPLITS, other=-float("inf"))
    maximum = tl.max(maxima, axis=0)
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    weight = tl.exp2(maxima - shift)
    mass = tl.load(Mass + offset, split < SPLITS, other=0.0)
    subtotal = tl.load(Partial + offset[:, None] * 128 + columns[None, :], split[:, None] < SPLITS, other=0.0)
    denom = tl.maximum(tl.sum(weight * mass, axis=0), 1.0)
    tl.store(Out + row * 128 + columns, tl.sum(subtotal * weight[:, None], axis=0) / denom)


@triton.jit
def _decode_page_part(
    Q, K, V, QS, KS, VS, Table, Length, Partial, Maxima, Mass,
    PAGES: tl.constexpr, KEYS: tl.constexpr, SPLITS: tl.constexpr, PART: tl.constexpr,
    BLOCK_K: tl.constexpr, SCALE: tl.constexpr, K_PAGE_STRIDE: tl.constexpr,
    V_PAGE_STRIDE: tl.constexpr, KS_PAGE_STRIDE: tl.constexpr, VS_PAGE_STRIDE: tl.constexpr,
    UNROLL: tl.constexpr,
):
    split = tl.program_id(0)
    kv_head = tl.program_id(1)
    q_head = tl.arange(0, 16)
    dim = tl.arange(0, 128)
    q_row = kv_head * 8 + q_head
    query = tl.load(Q + q_row[:, None] * 128 + dim[None, :], q_head[:, None] < 8, other=0)
    query_scale = tl.load(QS + q_row, q_head < 8, other=0) * SCALE
    length = tl.minimum(tl.load(Length), KEYS)
    maximum = tl.full((16,), -float("inf"), tl.float32)
    mass = tl.zeros((16,), tl.float32)
    accum = tl.zeros((16, 128), tl.float32)
    for chunk in tl.range(0, PART // BLOCK_K, loop_unroll_factor=UNROLL):
        token = split * PART + chunk * BLOCK_K + tl.arange(0, BLOCK_K)
        page = tl.load(Table + token // 64, token < length, other=-1)
        valid = (token < length) & (page >= 0) & (page < PAGES)
        physical = tl.where(valid, page, 0).to(tl.int64)
        slot = token % 64 * 4 + kv_head
        k_start = physical * K_PAGE_STRIDE + slot * 128
        v_start = physical * V_PAGE_STRIDE + slot * 128
        k = tl.load(K + k_start[:, None] + dim[None, :], valid[:, None], other=0)
        ks = tl.load(KS + physical * KS_PAGE_STRIDE + slot, valid, other=0.0)
        scores = tl.dot(query, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
        scores = tl.where(valid[None, :], scores * (query_scale[:, None] * ks[None, :]), -float("inf"))
        block_max = tl.max(scores, axis=1)
        if PART > BLOCK_K:
            row_max = tl.maximum(maximum, block_max)
        else:
            row_max = block_max
        shift = tl.where(row_max == -float("inf"), 0.0, row_max)
        p = tl.exp2(scores - shift[:, None])
        if PART > BLOCK_K:
            carry = tl.exp2(maximum - shift)
            accum *= carry[:, None]
            mass *= carry
        mass += tl.sum(p, axis=1)
        maximum = row_max
        v = tl.load(V + v_start[:, None] + dim[None, :], valid[:, None], other=0).to(tl.float16)
        vs = tl.load(VS + physical * VS_PAGE_STRIDE + slot, valid, other=0.0)
        weights = (p * vs[None, :]).to(tl.float16)
        accum = tl.dot(weights, v, accum)
    row = q_row * SPLITS + split
    tl.store(Partial + row[:, None] * 128 + dim[None, :], accum, q_head[:, None] < 8)
    tl.store(Maxima + row, maximum, q_head < 8)
    tl.store(Mass + row, mass, q_head < 8)


def decode_page_attention(q, key, value, table, lengths, max_keys, out, *,
                          block_k=64, split=256, num_warps=2, unroll=1, kpack=2,
                          merge_columns=128, page_mode=0):
    """Consume the shared cache layout and merge numerators with the common FP32 reduction."""
    if (q.codes.shape != (1, 32, 128) or key.codes.shape[1:] != (64, 4, 128)
            or value.codes.shape != key.codes.shape or table.shape[0] != 1 or lengths.numel() != 1
            or q.bits != 8 or key.bits != 8 or value.bits != 8 or not out.is_contiguous()
            or key.page_head_major or key.page_transposed or value.page_head_major or value.page_transposed):
        raise ValueError("Expected one BW1000 query and slot-major 64-token INT8 pages")
    if block_k not in (32, 64, 128, 256) or split < block_k or split % block_k:
        raise ValueError("Decode split must contain one or more full key blocks")
    if max_keys < 1 or max_keys > table.shape[1] * 64:
        raise ValueError("Decode key limit must fit the page table")
    if page_mode and (block_k != 64 or split != 64):
        raise ValueError("A single-page decode launch requires 64-key blocks and splits")
    splits = triton.cdiv(max_keys, split)
    local = torch.empty((32, splits, 128), device=out.device, dtype=torch.float32)
    maximum = torch.empty((32, splits), device=out.device, dtype=torch.float32)
    mass = torch.empty_like(maximum)
    operands = (q.codes, key.codes, value.codes, q.scales, key.scales, value.scales,
                table, lengths, local, maximum, mass, key.codes.shape[0], max_keys, splits)
    scale_and_strides = (128 ** -0.5 * math.log2(math.e), key.codes.stride(0), value.codes.stride(0),
                         key.scales.stride(0), value.scales.stride(0))
    if page_mode:
        _decode_one_page[(splits, 4)](
            *operands, *scale_and_strides, page_mode == 2, num_warps=num_warps, num_stages=1, kpack=kpack,
        )
    else:
        _decode_page_part[(splits, 4)](
            *operands, split, block_k, *scale_and_strides, unroll, num_warps=num_warps, num_stages=1, kpack=kpack,
        )
    if merge_columns in (16, 32, 64):
        _merge_columns[(32, 128 // merge_columns)](
            local, maximum, mass, out, splits, triton.next_power_of_2(splits), merge_columns, num_warps=4,
        )
    else:
        _merge_attention[(32,)](
            local, maximum, mass, out, 0, 1, 128, 128, 128, splits, triton.next_power_of_2(splits), 128, False,
        )
    return out
