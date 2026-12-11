"""Fused INT8 QK and PV attention over INT8 or packed INT4 activations."""

import math
import os

import torch
import triton
import triton.language as tl

from portable.triton_load import is_kunlun_backend

from .kernel_utils import exp_weight, load_codes, load_packed_matrix, program_ranges
from .tensors import QuantizedRows, attention_shape, contiguous_paged_scales, paged_cache_shape


@triton.jit
def _paged_location(tables_ptr, batch, kv_head, start, key, seq_len, PAGE_SIZE: tl.constexpr,
                    PAGES: tl.constexpr, TABLE_STRIDE: tl.constexpr, KV_HEADS: tl.constexpr, BLOCK_K: tl.constexpr):
    valid = key < seq_len
    if PAGE_SIZE % BLOCK_K == 0:
        page = tl.load(tables_ptr + batch * TABLE_STRIDE + start // PAGE_SIZE)
        # All keys in this tile belong to the same page. Keep lane offsets affine.
        slot = start % PAGE_SIZE + tl.arange(0, BLOCK_K)
    else:
        page = tl.load(tables_ptr + batch * TABLE_STRIDE + key // PAGE_SIZE, mask=valid, other=-1)
        slot = key % PAGE_SIZE
    valid = valid & (page >= 0) & (page < PAGES)
    in_page = slot * KV_HEADS + kv_head % KV_HEADS
    return page.to(tl.int64), in_page, valid


@triton.jit
def _load_value_tile(ptr, row, value_dim, valid, WIDTH: tl.constexpr, STRIDE: tl.constexpr,
                     BLOCK: tl.constexpr, PACKED: tl.constexpr, DIRECT_NIBBLES: tl.constexpr):
    if PACKED:
        codes = load_packed_matrix(ptr, row, valid, WIDTH, STRIDE, BLOCK, DIRECT_NIBBLES)
    else:
        codes = load_codes(ptr, row[:, None], value_dim[None, :], valid[:, None] & (value_dim[None, :] < WIDTH),
                           STRIDE, False, True)
    return codes.to(tl.int8)


@triton.jit
def _load_page_tile(ptr, offset, slot, PAGE: tl.constexpr, WIDTH: tl.constexpr,
                    KEY_STRIDE: tl.constexpr, BLOCK_K: tl.constexpr, TRANSPOSED: tl.constexpr):
    if TRANSPOSED:
        tile = tl.make_block_ptr(ptr + offset, (PAGE, WIDTH), (1, PAGE),
                                 (slot, 0), (BLOCK_K, WIDTH), (0, 1))
    else:
        tile = tl.make_block_ptr(ptr + offset, (PAGE, WIDTH), (KEY_STRIDE, 1),
                                 (slot, 0), (BLOCK_K, WIDTH), (1, 0))
    return tl.load(tile)


@triton.jit
def _paged_value_sums(
    values_ptr, tables_ptr, lengths_ptr, value_sums_ptr, KEYS: tl.constexpr, KV_HEADS: tl.constexpr,
    WIDTH: tl.constexpr, STRIDE: tl.constexpr, PACKED: tl.constexpr, PAGE_SIZE: tl.constexpr,
    PAGES: tl.constexpr, PAGE_STRIDE: tl.constexpr, TABLE_STRIDE: tl.constexpr,
    TILES: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr, DIRECT_NIBBLES: tl.constexpr,
):
    tile, kv_head = tl.program_id(0), tl.program_id(1)
    batch = kv_head // KV_HEADS
    seq_len = tl.minimum(tl.maximum(tl.load(lengths_ptr + batch), 0), KEYS)
    start = tile * BLOCK_K
    key = start + tl.arange(0, BLOCK_K)
    page, in_page, valid = _paged_location(tables_ptr, batch, kv_head, start, key, seq_len,
                                          PAGE_SIZE, PAGES, TABLE_STRIDE, KV_HEADS, BLOCK_K)
    row = page * PAGE_STRIDE + in_page * STRIDE
    dim = tl.arange(0, BLOCK_V)
    values = _load_value_tile(values_ptr, row, dim, valid, WIDTH, 1, BLOCK_V, PACKED, DIRECT_NIBBLES)
    sums = tl.sum(values.to(tl.int32), axis=0)
    tl.store(value_sums_ptr + (kv_head * TILES + tile) * WIDTH + dim, sums, dim < WIDTH)


@triton.jit
def _staged_value(ptr, descriptor, kv_head, start, CAPACITY: tl.constexpr, WIDTH: tl.constexpr,
                  BLOCK_K: tl.constexpr, TILED_VALUE: tl.constexpr, MUSA_TME: tl.constexpr,
                  ROW_MAJOR_VALUE: tl.constexpr):
    if ROW_MAJOR_VALUE:
        return _load_page_tile(ptr, kv_head * CAPACITY * WIDTH, start, CAPACITY,
                               WIDTH, WIDTH, BLOCK_K, False)
    elif TILED_VALUE:
        tile = kv_head * (CAPACITY // BLOCK_K) + start // BLOCK_K
        if MUSA_TME:
            return tl.trans(descriptor.load([tile * WIDTH, 0]))
        else:
            return _load_page_tile(ptr, tile * WIDTH * BLOCK_K, 0, BLOCK_K, WIDTH, 1, BLOCK_K, True)
    elif MUSA_TME:
        return tl.trans(descriptor.load([kv_head * WIDTH, start]))
    else:
        return _load_page_tile(ptr, kv_head * WIDTH * CAPACITY, start, CAPACITY, WIDTH, 1, BLOCK_K, True)


@triton.jit
def _attention(
    q_ptr, k_ptr, v_ptr, qs_ptr, ks_ptr, vs_ptr, output_ptr, max_ptr, sum_ptr,
    tables_ptr, lengths_ptr, offsets_ptr, value_sums_ptr,
    QUERIES: tl.constexpr, KEYS: tl.constexpr, HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
    Q_WIDTH: tl.constexpr, V_WIDTH: tl.constexpr, Q_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    SCALE_LOG2: tl.constexpr, CAUSAL: tl.constexpr, QUERY_START: tl.constexpr,
    PACKED: tl.constexpr, LOG2_GRID: tl.constexpr, PV_INT8: tl.constexpr, GROUP_DECODE: tl.constexpr,
    PAGED: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGES: tl.constexpr, TABLE_STRIDE: tl.constexpr,
    K_PAGE_STRIDE: tl.constexpr, V_PAGE_STRIDE: tl.constexpr,
    KS_PAGE_STRIDE: tl.constexpr, VS_PAGE_STRIDE: tl.constexpr,
    TOTAL_QUERY_TOKENS: tl.constexpr,
    SPLITS: tl.constexpr, KEYS_PER_SPLIT: tl.constexpr, BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_V: tl.constexpr, REUSE_VALUE_SUMS: tl.constexpr,
    ORDERED_PAGES: tl.constexpr, DIRECT_NIBBLES: tl.constexpr, VECTOR_DECODE: tl.constexpr = False,
    HEAD_MAJOR_SCALES: tl.constexpr = False, FOLD_VALUE_SCALE: tl.constexpr = False,
    TRANSPOSE_V: tl.constexpr = False, PAGE_TILES: tl.constexpr = False,
    QUERY_HEAD_GROUP: tl.constexpr = 1, K_TME_DESC=None, V_TME_DESC=None,
    MUSA_TME: tl.constexpr = False, Q_TME_DESC=None, Q_TME: tl.constexpr = False,
    STAGED_KV: tl.constexpr = False, CAPACITY: tl.constexpr = 0, PACK_QUERY: tl.constexpr = False,
    REVERSE_PV: tl.constexpr = False, TILED_VALUE: tl.constexpr = False, SPLIT_CAUSAL: tl.constexpr = False,
    INDEPENDENT_PV: tl.constexpr = False, FIXED_PV: tl.constexpr = False,
    guard=None, GUARD_MODE: tl.constexpr = 0, GUARD_STRIDE: tl.constexpr = 1,
    BLOCK_IO: tl.constexpr = False, full_geometry=None, FULL_PREFIX: tl.constexpr = False,
    ROW_MAJOR_VALUE: tl.constexpr = False, AFFINE_QUERY: tl.constexpr = False,
):
    query_block = tl.program_id(0)
    if BLOCK_IO:
        query_block = tl.num_programs(0) - 1 - query_block
    head = tl.program_id(1)
    if GUARD_MODE:
        guard_index = (query_block * tl.num_programs(1) + head) * GUARD_STRIDE
    if GUARD_MODE == 2:
        recover = tl.load(guard + guard_index) != 0
    split = tl.program_id(2)
    query0 = query_block * BLOCK_Q
    query = query0 + tl.arange(0, BLOCK_Q)
    query_token = query // QUERY_HEAD_GROUP
    head_group_start = head * QUERY_HEAD_GROUP
    if GROUP_DECODE:
        group: tl.constexpr = HEADS // KV_HEADS
        kv_head = head
        batch = head // KV_HEADS
        q_row = kv_head * group + query
        valid_query = query < group
    else:
        batch = head_group_start // HEADS
        kv_head = batch * KV_HEADS + (head_group_start % HEADS) // (HEADS // KV_HEADS)
        q_row = head * QUERIES + query
        valid_query = query_token < QUERIES
    if PAGED:
        seq_len = tl.minimum(tl.maximum(tl.load(lengths_ptr + batch), 0), KEYS)
        token_start = tl.load(offsets_ptr + batch)
        token_end = tl.load(offsets_ptr + batch + 1)
        query_count = token_end - token_start
        query_base = seq_len - query_count
        layout_valid = (token_start >= 0) & (token_end <= TOTAL_QUERY_TOKENS)
        layout_valid = layout_valid & (query_count > 0) & (query_count <= QUERIES)
        metadata_valid = layout_valid & (query_base >= 0)
        if GROUP_DECODE:
            q_row = token_start * HEADS + (head % KV_HEADS) * group + query
            query_block_valid = metadata_valid
        else:
            q_row = (token_start + query_token) * HEADS + head_group_start % HEADS + query % QUERY_HEAD_GROUP
            valid_query = valid_query & (query_token < query_count)
            query_block_valid = metadata_valid & (query0 // QUERY_HEAD_GROUP < query_count)
        # A padded query still owns an output row and must write zeros or empty partials.
        write_query = valid_query & layout_valid
        valid_query = valid_query & metadata_valid
        if FULL_PREFIX:
            complete = tl.load(full_geometry + batch * 16) != 0
            query_block_valid = query_block_valid & complete
        if GUARD_MODE == 2:
            query_block_valid = query_block_valid & recover
            valid_query = valid_query & recover
            write_query = write_query & recover
    else:
        seq_len = KEYS
        query_base = QUERY_START
        write_query = valid_query
    depth = tl.arange(0, BLOCK_D)
    value_dim = tl.arange(0, BLOCK_V)
    if PACK_QUERY:
        query_tile_offset = (head % (HEADS // QUERY_HEAD_GROUP)) * TOTAL_QUERY_TOKENS * QUERY_HEAD_GROUP
        query_row = query_tile_offset + (token_start + query_token) * QUERY_HEAD_GROUP + query % QUERY_HEAD_GROUP
    else:
        query_row = q_row
    if Q_TME:
        first_query = tl.where(query_block_valid, token_start + query0, 0).to(tl.int32)
        q_codes = Q_TME_DESC.load([first_query, (head % HEADS) * Q_WIDTH])
    elif PACK_QUERY and (BLOCK_IO or AFFINE_QUERY):
        q_base = (head % (HEADS // QUERY_HEAD_GROUP)) * TOTAL_QUERY_TOKENS * QUERY_HEAD_GROUP * Q_WIDTH
        q_start = tl.where(query_block_valid, token_start * QUERY_HEAD_GROUP + query0, 0)
        q_tile = tl.make_block_ptr(q_ptr + q_base, (TOTAL_QUERY_TOKENS * QUERY_HEAD_GROUP, Q_WIDTH),
                                   (Q_WIDTH, 1), (q_start, 0), (BLOCK_Q, Q_WIDTH), (1, 0))
        q_codes = tl.load(q_tile, boundary_check=(0,), padding_option="zero")
    elif PACKED:
        q_codes = load_packed_matrix(q_ptr, query_row, valid_query, Q_WIDTH, Q_STRIDE, BLOCK_D, DIRECT_NIBBLES)
    else:
        q_codes = load_codes(
            q_ptr, query_row[:, None], depth[None, :], valid_query[:, None] & (depth[None, :] < Q_WIDTH),
            Q_STRIDE, False, True,
        )
    q_scales = tl.load(qs_ptr + query_row, valid_query, other=0.0)
    if STAGED_KV:
        q_scales *= SCALE_LOG2
    LOGIT_FACTOR: tl.constexpr = 1.0 if STAGED_KV else SCALE_LOG2

    TRANSPOSE_PV: tl.constexpr = REVERSE_PV or (MUSA_TME and QUERIES > 1)
    REDUCE_K: tl.constexpr = 0 if TRANSPOSE_PV else 1
    row_max = tl.full((BLOCK_Q,), -float("inf"), tl.float32)
    row_sum = tl.zeros((BLOCK_Q,), tl.float32)
    if TRANSPOSE_PV:
        numerator = tl.zeros((BLOCK_V, BLOCK_Q), tl.float32)
    else:
        numerator = tl.zeros((BLOCK_Q, BLOCK_V), tl.float32)
    key0 = split * KEYS_PER_SPLIT
    end = tl.minimum(key0 + KEYS_PER_SPLIT, seq_len)
    if CAUSAL:
        if GROUP_DECODE:
            end = tl.minimum(end, query_base + 1)
        else:
            end = tl.minimum(end, (query0 + BLOCK_Q) // QUERY_HEAD_GROUP + query_base)
    if PAGED:
        end = tl.where(query_block_valid, end, key0)
    if SPLIT_CAUSAL:
        first_partial_tile = (query_base + query0 // QUERY_HEAD_GROUP + 1) // BLOCK_K * BLOCK_K
        boundary = tl.maximum(key0, tl.minimum(end, first_partial_tile))
    for phase in tl.static_range(0, 2 if SPLIT_CAUSAL else 1):
        if SPLIT_CAUSAL:
            phase_begin = key0 if phase == 0 else boundary
            phase_end = boundary if phase == 0 else end
        else:
            phase_begin, phase_end = key0, end
        for start in range(phase_begin, phase_end, BLOCK_K):
            key = start + tl.arange(0, BLOCK_K)
            if STAGED_KV:
                key_row = kv_head * CAPACITY + key
                k_scales = tl.load(ks_ptr + key_row)
                valid_key = k_scales >= 0
            elif PAGED:
                page, in_page, valid_key = _paged_location(tables_ptr, batch, kv_head, start, key, seq_len,
                                                          PAGE_SIZE, PAGES, TABLE_STRIDE, KV_HEADS, BLOCK_K)
                if ORDERED_PAGES:
                    # Materialized pages initialize holes to zero. Load them directly,
                    # and use the table only to exclude them from the softmax.
                    token = batch.to(tl.int64) * (TABLE_STRIDE * PAGE_SIZE) + key
                    kv_row = token * KV_HEADS + kv_head % KV_HEADS
                    k_row, v_row, ks_row, vs_row = kv_row, kv_row, kv_row, kv_row
                    k_stride: tl.constexpr = Q_STRIDE
                    v_stride: tl.constexpr = V_STRIDE
                    loadable_key = key < seq_len
                else:
                    k_row = page * K_PAGE_STRIDE + in_page * Q_STRIDE
                    v_row = page * V_PAGE_STRIDE + in_page * V_STRIDE
                    if HEAD_MAJOR_SCALES:
                        scale_row = (kv_head % KV_HEADS) * PAGE_SIZE + start % PAGE_SIZE + tl.arange(0, BLOCK_K)
                    else:
                        scale_row = in_page
                    ks_row = page * KS_PAGE_STRIDE + scale_row
                    vs_row = page * VS_PAGE_STRIDE + scale_row
                    k_stride: tl.constexpr = 1
                    v_stride: tl.constexpr = 1
                    loadable_key = valid_key
            else:
                valid_key = key < seq_len
                loadable_key = valid_key
                kv_row = kv_head * KEYS + key
                k_row, v_row, ks_row, vs_row = kv_row, kv_row, kv_row, kv_row
                k_stride: tl.constexpr = Q_STRIDE
                v_stride: tl.constexpr = V_STRIDE
            if STAGED_KV:
                if MUSA_TME:
                    k_tile = K_TME_DESC.load([kv_head * CAPACITY + start, 0])
                else:
                    k_tile = _load_page_tile(k_ptr, kv_head * CAPACITY * Q_WIDTH, start,
                                             CAPACITY, Q_WIDTH, Q_WIDTH, BLOCK_K, False)
                k_codes = tl.trans(k_tile)
            elif MUSA_TME:
                safe_page = tl.where((page >= 0) & (page < PAGES), page, 0).to(tl.int32)
                key_page_rows: tl.constexpr = K_PAGE_STRIDE // (KV_HEADS * Q_WIDTH)
                k_tile = K_TME_DESC.load([safe_page * key_page_rows + start % PAGE_SIZE,
                                          (kv_head % KV_HEADS) * Q_WIDTH])
                k_codes = tl.trans(k_tile)
            elif PAGE_TILES:
                # Read a whole affine tile from one safe page. Invalid keys are masked in the scores.
                safe_page = tl.where((page >= 0) & (page < PAGES), page, 0)
                k_offset = safe_page * K_PAGE_STRIDE + (kv_head % KV_HEADS) * Q_STRIDE
                k_codes = tl.trans(_load_page_tile(k_ptr, k_offset, start % PAGE_SIZE, PAGE_SIZE, Q_WIDTH,
                                                    KV_HEADS * Q_STRIDE, BLOCK_K, False))
            elif PACKED:
                k_codes = tl.trans(load_packed_matrix(k_ptr, k_row, loadable_key, Q_WIDTH, k_stride, BLOCK_D, DIRECT_NIBBLES))
            else:
                # Load contiguous head rows from the cache before arranging K for QK.
                k_codes = tl.trans(load_codes(
                    k_ptr, k_row[:, None], depth[None, :], loadable_key[:, None] & (depth[None, :] < Q_WIDTH),
                    k_stride, False, True,
                ))
            if STAGED_KV and BLOCK_IO:
                v_codes = _staged_value(v_ptr, V_TME_DESC, kv_head, start, CAPACITY, V_WIDTH,
                                        BLOCK_K, TILED_VALUE, MUSA_TME, ROW_MAJOR_VALUE)
            if not STAGED_KV:
                k_scales = tl.load(ks_ptr + ks_row, loadable_key, other=0.0)
            if TRANSPOSE_PV:
                # Keep scores and P in key-major order through the second SQMMA.
                qk = tl.dot(tl.trans(k_codes), tl.trans(q_codes), out_dtype=tl.int32)
                scores = qk.to(tl.float32) * (k_scales[:, None] * q_scales[None, :] * LOGIT_FACTOR)
            else:
                if VECTOR_DECODE:
                    # FP32 represents the integer products and sums exactly at this head width.
                    qk = tl.sum(q_codes[:, None, :].to(tl.float32)
                                * tl.trans(k_codes)[None, :, :].to(tl.float32), axis=2)
                else:
                    qk = tl.dot(q_codes, k_codes, out_dtype=tl.int32)
                scores = qk.to(tl.float32) * (q_scales[:, None] * k_scales[None, :] * LOGIT_FACTOR)
            if LOG2_GRID:
                scores = tl.floor(scores + 0.5)
            if FULL_PREFIX:
                if not SPLIT_CAUSAL or phase == 1:
                    valid = key[None, :] <= query_token[:, None] + query_base
                    if TRANSPOSE_PV:
                        valid = tl.trans(valid)
                    scores = tl.where(valid, scores, -float("inf"))
            else:
                valid = valid_query[:, None] & valid_key[None, :]
                if CAUSAL and (not SPLIT_CAUSAL or phase == 1):
                    if GROUP_DECODE:
                        valid = valid & (key[None, :] <= query_base)
                    elif PAGE_TILES or MUSA_TME:
                        if start + BLOCK_K > query0 // QUERY_HEAD_GROUP + query_base + 1:
                            valid = valid & (key[None, :] <= query_token[:, None] + query_base)
                    else:
                        valid = valid & (key[None, :] <= query_token[:, None] + query_base)
                if TRANSPOSE_PV:
                    valid = tl.trans(valid)
                scores = tl.where(valid, scores, -float("inf"))
            if FIXED_PV:
                # The fixed anchor is for measuring loop-carried PV on bounded test scores.
                weights = tl.exp2(scores - 4.0)
                row_sum += tl.sum(weights, axis=REDUCE_K)
                if GUARD_MODE == 1:
                    weights = tl.minimum(weights, 32768.0)
                new_max = row_max
            else:
                new_max = tl.maximum(row_max, tl.max(scores, axis=REDUCE_K))
                finite_max = tl.where(new_max == -float("inf"), 0.0, new_max)
                history = exp_weight(row_max - finite_max, LOG2_GRID)
                if TRANSPOSE_PV:
                    weights = exp_weight(scores - finite_max[None, :], LOG2_GRID)
                else:
                    weights = exp_weight(scores - finite_max[:, None], LOG2_GRID)
                row_sum = row_sum * history + tl.sum(weights, axis=REDUCE_K)

            if STAGED_KV or FOLD_VALUE_SCALE or (MUSA_TME and QUERIES > 1):
                weighted = weights
            else:
                v_scales = tl.load(vs_ptr + vs_row, loadable_key, other=0.0)
                weighted = weights * v_scales[None, :]
            if not FIXED_PV:
                if TRANSPOSE_PV:
                    numerator = numerator * history[None, :]
                else:
                    numerator = numerator * history[:, None]
            if PV_INT8:
                p_scale = tl.max(weighted, axis=1) * (1.0 / 255.0)
                denominator = tl.maximum(p_scale, 1.0e-30)
                probabilities = tl.minimum(tl.floor(weighted / denominator[:, None] + 0.5), 255.0)
                if not VECTOR_DECODE:
                    p_codes = (probabilities - 128.0).to(tl.int8)
            if STAGED_KV:
                if not BLOCK_IO:
                    v_codes = _staged_value(v_ptr, V_TME_DESC, kv_head, start, CAPACITY, V_WIDTH,
                                            BLOCK_K, TILED_VALUE, MUSA_TME, ROW_MAJOR_VALUE)
            elif MUSA_TME:
                value_page_rows: tl.constexpr = V_PAGE_STRIDE // (KV_HEADS * V_WIDTH)
                v_codes = V_TME_DESC.load([safe_page * value_page_rows + start % PAGE_SIZE,
                                           (kv_head % KV_HEADS) * V_WIDTH])
            elif PAGE_TILES:
                v_offset = safe_page * V_PAGE_STRIDE + (kv_head % KV_HEADS) * (V_WIDTH * PAGE_SIZE)
                v_codes = _load_page_tile(v_ptr, v_offset, start % PAGE_SIZE, PAGE_SIZE, V_WIDTH,
                                           1, BLOCK_K, True)
            elif TRANSPOSE_V:
                value_base = page * V_PAGE_STRIDE + (kv_head % KV_HEADS) * (V_WIDTH * PAGE_SIZE)
                value_slot = in_page // KV_HEADS
                v_codes = tl.load(
                    v_ptr + value_base + value_slot[:, None] + value_dim[None, :] * PAGE_SIZE,
                    mask=loadable_key[:, None] & (value_dim[None, :] < V_WIDTH),
                    other=0,
                )
            else:
                v_codes = _load_value_tile(v_ptr, v_row, value_dim, loadable_key, V_WIDTH, v_stride, BLOCK_V, PACKED,
                                           DIRECT_NIBBLES)
            if PV_INT8:
                if VECTOR_DECODE:
                    pv = tl.sum(probabilities[:, :, None] * v_codes[None, :, :].to(tl.float32), axis=1)
                else:
                    pv = tl.dot(p_codes, v_codes, out_dtype=tl.int32)
                    # Undo the probability zero-point in the integer accumulator.
                    if REUSE_VALUE_SUMS:
                        tiles: tl.constexpr = tl.cdiv(KEYS, BLOCK_K)
                        value_sum = tl.load(value_sums_ptr + (kv_head * tiles + start // BLOCK_K) * V_WIDTH + value_dim,
                                            mask=value_dim < V_WIDTH, other=0)
                    else:
                        value_sum = tl.sum(v_codes.to(tl.int32), axis=0)
                    pv += value_sum[None, :] * 128
                numerator += pv.to(tl.float32) * p_scale[:, None]
            elif TRANSPOSE_PV:
                fp_value = tl.trans(v_codes).to(tl.float16)
                fp_weight = weighted.to(tl.float16)
                if INDEPENDENT_PV:
                    numerator += tl.dot(fp_value, fp_weight, out_dtype=tl.float32)
                else:
                    numerator = tl.dot(fp_value, fp_weight, numerator)
            else:
                fp_weight = weighted.to(tl.float16)
                fp_value = v_codes.to(tl.float16)
                if INDEPENDENT_PV:
                    numerator += tl.dot(fp_weight, fp_value, out_dtype=tl.float32)
                else:
                    numerator = tl.dot(fp_weight, fp_value, numerator)
            row_max = new_max

    if GUARD_MODE == 1:
        # The mass bounds both the largest FP16 weight and rounding of very small weights.
        within = (row_sum >= 1.0) & (row_sum <= 32768.0)
        unsafe = tl.sum((valid_query & ~within).to(tl.int32), axis=0) > 0
        if FULL_PREFIX:
            unsafe = unsafe | ~complete
        tl.store(guard + guard_index, unsafe.to(tl.int32))
    if FOLD_VALUE_SCALE:
        numerator *= tl.load(vs_ptr + kv_head % KV_HEADS).to(tl.float32)
    if SPLITS > 1:
        if PAGED or GROUP_DECODE:
            target_row = q_row * SPLITS + split
        else:
            target_row = (head * SPLITS + split) * QUERIES + query
        tl.store(max_ptr + target_row, row_max, write_query)
        tl.store(sum_ptr + target_row, row_sum, write_query)
    else:
        target_row = q_row
        if FIXED_PV:
            divisor = tl.where(row_sum > 0, row_sum, 1.0)
        else:
            divisor = tl.maximum(row_sum, 1.0)
        if TRANSPOSE_PV:
            numerator = numerator / divisor[None, :]
        else:
            numerator = numerator / divisor[:, None]
    if TRANSPOSE_PV:
        numerator = tl.trans(numerator)
    tl.store(
        output_ptr + target_row[:, None] * OUT_STRIDE + value_dim[None, :], numerator,
        write_query[:, None] & (value_dim[None, :] < OUT_STRIDE),
    )


@triton.jit
def _merge_attention(
    partial_ptr, max_ptr, sum_ptr, output_ptr, first_row, QUERIES: tl.constexpr, V_WIDTH: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr, OUT_STRIDE: tl.constexpr,
    SPLITS: tl.constexpr, BLOCK_SPLITS: tl.constexpr, BLOCK_V: tl.constexpr, LOG2_GRID: tl.constexpr,
):
    row = first_row + tl.program_id(0)
    split = tl.arange(0, BLOCK_SPLITS)
    dim = tl.arange(0, BLOCK_V)
    partial_row = (row // QUERIES * SPLITS + split) * QUERIES + row % QUERIES
    maxima = tl.load(max_ptr + partial_row, split < SPLITS, other=-float("inf"))
    local_sums = tl.load(sum_ptr + partial_row, split < SPLITS, other=0.0)
    maximum = tl.max(maxima, axis=0)
    max_finite = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = exp_weight(maxima - max_finite, LOG2_GRID)
    denominator = tl.maximum(tl.sum(weights * local_sums, axis=0), 1.0)
    partial = tl.load(
        partial_ptr + partial_row[:, None] * PARTIAL_STRIDE + dim[None, :],
        (split[:, None] < SPLITS) & (dim[None, :] < V_WIDTH), other=0.0,
    )
    result = tl.sum(partial * weights[:, None], axis=0) / denominator
    tl.store(output_ptr + row * OUT_STRIDE + dim, result, dim < OUT_STRIDE)


def low_bit_attention(
    q: QuantizedRows, k: QuantizedRows, v: QuantizedRows, *,
    causal: bool = False, query_start: int | None = None, softmax_scale: float | None = None,
    log2: bool = False, pv_int8: bool = True, block_queries: int = 32, block_keys: int = 64,
    keys_per_split: int | None = None, grouped_decode: bool = True, output_dtype: torch.dtype = torch.float16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute fused causal or dense GQA with row scales and optional split KV."""
    shape = attention_shape(q, k, v, causal, query_start)
    return _launch_attention(q, k, v, shape, causal=causal, softmax_scale=softmax_scale, log2=log2,
                             pv_int8=pv_int8, block_queries=block_queries, block_keys=block_keys,
                             keys_per_split=keys_per_split, grouped_decode=grouped_decode,
                             output_dtype=output_dtype, out=out)


def low_bit_paged_attention(
    q: QuantizedRows, k: QuantizedRows, v: QuantizedRows, block_table: torch.Tensor,
    seq_lens: torch.Tensor, query_start_loc: torch.Tensor, *, max_query_len: int,
    max_seq_len: int | None = None, causal: bool = True, softmax_scale: float | None = None,
    log2: bool = False, pv_int8: bool = True, block_queries: int = 32, block_keys: int = 64,
    keys_per_split: int | None = None, grouped_decode: bool = True,
    output_dtype: torch.dtype = torch.float16, out: torch.Tensor | None = None,
    reuse_value_sums: bool = False, stage_active_kv: bool = False,
    value_head_scales: torch.Tensor | None = None, running_max: bool = False, paired_pv: bool = False,
    carry_pv: bool = False, num_stages: int | None = None,
    fold_value_scale: bool = False, num_warps: int = 4, transpose_value_pages: bool = False,
    query_head_group: int = 1,
    use_tuned_tile: bool = True, musa_tme: bool = False, prefill_layout: str = 'default',
    prefill_value_tiled: bool = False, prefill_split_causal: bool = False, prefill_pipeline: bool = False,
    prefill_accumulator: str = 'fused', prefill_block_io: bool = False, prefill_resources: dict | None = None,
    prefill_full_prefix: bool = False, prefill_row_major_value: bool = False, prefill_affine_query: bool = False,
) -> torch.Tensor:
    """Read paged KV for trailing queries, optionally using fixed value head scales.

    The fixed scales must be the positive, finite scales used to encode all V pages.
    The Ascend prefill path uses a zero-point-zero, fixed probability scale for INT8 PV.
    Paired PV applies the running FP16 probability anchor once per two adjacent pages.
    Carry PV uses a fixed BF16 prefix anchor when the device confirms the score range.
    Folding applies a fixed V head scale after the FP16 PV accumulation.
    Transposing INT8 V pages places the reduction dimension of FP16 PV contiguously.
    Prefill tiles can group multiple query heads that share the same KV head.
    A matching FLAGOS_TLE_PAGED_TUNING profile supplies prefill launch parameters.
    Compatible MUSA prefill and decode tiles can read pages through TME.
    """
    if num_stages is not None and num_stages < 1:
        raise ValueError("num_stages must be positive")
    if running_max and (value_head_scales is None or pv_int8 or log2):
        raise ValueError("running-max paged prefill requires fixed V scales and floating Softmax with FP16 PV")
    if paired_pv and not running_max:
        raise ValueError("paired prefill PV requires running_max")
    if carry_pv and not paired_pv:
        raise ValueError("carry_pv requires paired prefill PV")
    if ((transpose_value_pages or v.page_transposed)
            and (q.bits != 8 or pv_int8 or stage_active_kv or value_head_scales is not None)):
        raise ValueError("transposed V pages require paged INT8 V with per-token scales and FP16 PV")
    _, page_size, kv_heads = paged_cache_shape(k, v)
    if fold_value_scale:
        if value_head_scales is None or pv_int8 or running_max:
            raise ValueError("folded V scales require the shared floating PV path and fixed head scales")
        from .cache import _validate_value_head_scales

        _validate_value_head_scales(value_head_scales, kv_heads, v.codes.device)
    if q.codes.ndim != 3 or q.width != k.width or q.codes.shape[1] < 1 or q.codes.shape[1] % kv_heads:
        raise ValueError("use [query tokens, query heads, head width] with whole KV head groups")
    if q.bits != k.bits or q.codes.device != k.codes.device:
        raise ValueError("Q and paged KV must use the same bit width and device")
    if (block_table.ndim != 2 or min(block_table.shape) < 1 or block_table.stride(-1) != 1):
        raise ValueError("block_table needs [batch, blocks] with contiguous rows")
    batch = block_table.shape[0]
    if (seq_lens.shape != (batch,) or query_start_loc.shape != (batch + 1,)
            or not seq_lens.is_contiguous() or not query_start_loc.is_contiguous()):
        raise ValueError("expected contiguous sequence lengths and cumulative query offsets")
    for metadata in (block_table, seq_lens, query_start_loc):
        if metadata.device != q.codes.device or metadata.dtype not in (torch.int32, torch.int64):
            raise ValueError("paged metadata must be integer tensors on the operator device")
    capacity = block_table.shape[1] * page_size
    keys = capacity if max_seq_len is None else max_seq_len
    if not 0 < max_query_len <= keys <= capacity:
        raise ValueError("query and sequence bounds must fit the page table capacity")
    shape = (batch, q.codes.shape[1], kv_heads, max_query_len, keys, 0)
    tuning_path = os.environ.get("FLAGOS_TLE_PAGED_TUNING") if use_tuned_tile else None
    if tuning_path and causal and max_query_len > 1 and not log2 and value_head_scales is None:
        from .paged_tuning import prefill_schedule, prefill_workload, tuned_tile

        workload = prefill_workload(
            shape, query_tokens=q.codes.shape[0], widths=(q.width, v.width), page_size=page_size,
            bits=q.bits, pv_int8=pv_int8, output_dtype=output_dtype,
            reuse_value_sums=reuse_value_sums, stage_active_kv=stage_active_kv,
            schedule=prefill_schedule(
                prefill_layout=prefill_layout, prefill_accumulator=prefill_accumulator,
                prefill_value_tiled=prefill_value_tiled, prefill_split_causal=prefill_split_causal,
                prefill_pipeline=prefill_pipeline, prefill_block_io=prefill_block_io,
                prefill_full_prefix=prefill_full_prefix, prefill_row_major_value=prefill_row_major_value,
                prefill_affine_query=prefill_affine_query,
            ),
        )
        selected = tuned_tile(tuning_path, q.codes.device, workload)
        if selected is not None:
            (block_queries, block_keys, keys_per_split, num_stages, num_warps,
             transpose_value_pages, query_head_group) = selected
    if (query_head_group < 1 or (q.codes.shape[1] // kv_heads) % query_head_group
            or block_queries % query_head_group or (query_head_group > 1 and max_query_len == 1)):
        raise ValueError("the query head group must divide the tile and each KV head's group of prefill queries")
    if stage_active_kv and q.codes.shape[0]:
        from .cache import materialize_active_kv

        q, k, v, block_table = materialize_active_kv(q, k, v, block_table, seq_lens, keys)
    return _launch_attention(q, k, v, shape, causal=causal, softmax_scale=softmax_scale, log2=log2,
                             pv_int8=pv_int8, block_queries=block_queries, block_keys=block_keys,
                             keys_per_split=keys_per_split, grouped_decode=grouped_decode,
                             output_dtype=output_dtype, out=out, paged=(block_table, seq_lens, query_start_loc),
                             reuse_value_sums=reuse_value_sums, ordered_pages=stage_active_kv,
                             value_head_scales=value_head_scales, running_max=running_max,
                             paired_pv=paired_pv, carry_pv=carry_pv,
                             num_stages=num_stages, fold_value_scale=fold_value_scale,
                             num_warps=num_warps, transpose_value_pages=transpose_value_pages,
                              query_head_group=query_head_group, musa_tme=musa_tme, prefill_layout=prefill_layout,
                              prefill_value_tiled=prefill_value_tiled, prefill_split_causal=prefill_split_causal,
                              prefill_pipeline=prefill_pipeline, prefill_accumulator=prefill_accumulator,
                              prefill_block_io=prefill_block_io, prefill_resources=prefill_resources,
                              prefill_full_prefix=prefill_full_prefix,
                              prefill_row_major_value=prefill_row_major_value,
                              prefill_affine_query=prefill_affine_query)


def _pad_dense_packed_rows(rows: QuantizedRows) -> QuantizedRows:
    if rows.width % 32 == 0:
        return rows
    width = max(32, triton.next_power_of_2(rows.width))
    codes = rows.codes
    if rows.width % 2:
        codes = torch.cat((codes[..., :-1], codes[..., -1:] & 15), dim=-1)
    codes = torch.nn.functional.pad(codes, (0, width // 2 - codes.shape[-1]))
    return QuantizedRows(codes, rows.scales, width, rows.bits)


@triton.jit
def _musa_prefill_stage_values(
    codes, scales, dest, ROWS: tl.constexpr, PAGE_ROWS: tl.constexpr,
    CODE_PAGE: tl.constexpr, SCALE_PAGE: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr,
    TRANSPOSED_HEADS: tl.constexpr = 0,
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    column = tl.arange(0, WIDTH)
    page, slot = row // PAGE_ROWS, row % PAGE_ROWS
    if TRANSPOSED_HEADS:
        page_size: tl.constexpr = PAGE_ROWS // TRANSPOSED_HEADS
        head, token = slot % TRANSPOSED_HEADS, slot // TRANSPOSED_HEADS
        source = (page * CODE_PAGE + head * WIDTH * page_size + token)[:, None] + column[None, :] * page_size
    else:
        source = (page * CODE_PAGE + slot * WIDTH)[:, None] + column[None, :]
    value = tl.load(codes + source, row[:, None] < ROWS, 0).to(tl.float32)
    scale = tl.load(scales + page * SCALE_PAGE + slot, row < ROWS, 0)
    tl.store(dest + row[:, None] * WIDTH + column[None, :], value * scale[:, None], row[:, None] < ROWS)


def _musa_kv_descriptors(k_codes, v_codes, v_scales, *, dequantize_v, value_transposed=False):
    if any(codes.data_ptr() % 16 or codes.stride(0) % codes.stride(1) for codes in (k_codes, v_codes)):
        return None, None, v_codes

    from triton.tools.tensor_descriptor import TensorDescriptor

    staged_v = v_codes
    if dequantize_v:
        # Apply V's per-row scale once before the FP16 PV loop in prefill.
        pages, slots, heads, width = v_codes.shape
        page_rows = slots * heads
        rows = pages * page_rows
        staged_v = torch.empty(v_codes.shape, dtype=torch.float16, device=v_codes.device)
        _musa_prefill_stage_values[(triton.cdiv(rows, 16),)](
            v_codes, v_scales, staged_v, rows, page_rows, v_codes.stride(0), v_scales.stride(0), width, 16,
            TRANSPOSED_HEADS=heads if value_transposed else 0, num_warps=4,
        )
    descriptors = []
    for codes in (k_codes, staged_v):
        pages, slots, heads, width = codes.shape
        row_width = heads * width
        page_rows = codes.stride(0) // row_width
        # Flatten the page stride into physical rows so the descriptor skips the per-page scale storage.
        physical_rows = (pages - 1) * page_rows + slots
        descriptors.append(TensorDescriptor(codes, [physical_rows, row_width], [row_width, 1], [slots, width]))
    return *descriptors, staged_v


def _launch_attention(q, k, v, shape, *, causal, softmax_scale, log2, pv_int8, block_queries,
                      block_keys, keys_per_split, grouped_decode, output_dtype, out, paged=None,
                      reuse_value_sums=False, ordered_pages=False, value_head_scales=None, running_max=False,
                      paired_pv=False, carry_pv=False, num_stages=None,
                       fold_value_scale=False, num_warps=4, transpose_value_pages=False, query_head_group=1,
                       musa_tme=False, prefill_layout='default', prefill_value_tiled=False,
                       prefill_split_causal=False, prefill_pipeline=False, prefill_accumulator='fused',
                       prefill_block_io=False, prefill_resources=None, prefill_full_prefix=False,
                       prefill_row_major_value=False, prefill_affine_query=False):
    batch, heads, kv_heads, queries, keys, start = shape
    device = q.codes.device
    if device.type == "cpu":
        raise ValueError("use accelerator tensors for the Triton-TLE kernel")
    if max(q.width, v.width) > 256:
        raise ValueError("head width must be at most 256")
    staged_kv = prefill_layout != 'default'
    if prefill_accumulator not in ('fused', 'outer', 'fixed-probe', 'guarded'):
        raise ValueError('unsupported Prefill accumulator schedule')
    if not staged_kv and (prefill_value_tiled or prefill_split_causal or prefill_pipeline
                          or prefill_accumulator != 'fused' or prefill_block_io
                          or prefill_row_major_value or prefill_affine_query):
        raise ValueError("Prefill staging options require a staged layout")
    if prefill_split_causal and not causal:
        raise ValueError("separating the causal tail requires causal Attention")
    if prefill_full_prefix and (prefill_accumulator != 'guarded' or not prefill_split_causal
                                or q.codes.shape[0] != batch * queries or (queries * query_head_group) % block_queries):
        raise ValueError("full-prefix layout needs guarded, aligned Prefill blocks with a separate causal tail")
    if prefill_row_major_value and (prefill_value_tiled or prefill_layout == 'staged-tme'):
        raise ValueError("row-major V requires the non-descriptor staged layout")
    if prefill_pipeline and device.type != "npu":
        raise ValueError("the dynamic Cube/Vector pipeline is an NPU compiler option")
    if prefill_layout not in ('default', 'staged', 'staged-reverse', 'staged-tme'):
        raise ValueError("unknown Prefill layout")
    if staged_kv and (
        paged is None or queries <= 1 or pv_int8 or q.bits != 8 or q.width != 128 or v.width != 128
        or q.codes.shape[-1] != 128 or v.codes.shape[-1] != 128 or k.codes.size(1) not in (64, 128)
        or log2 or transpose_value_pages or ordered_pages or fold_value_scale or value_head_scales is not None
        or (prefill_layout == 'staged-tme' and device.type != "musa")
    ):
        raise ValueError("staged Prefill needs paged W8A8 inputs, 128-wide heads and floating PV")
    query_choices = (16, 32, 64, 128, 256, 512) if staged_kv else (16, 32, 64, 128, 256)
    key_choices = (32, 64, 128, 256, 512) if staged_kv else (32, 64, 128)
    if block_queries not in query_choices or block_keys not in key_choices:
        raise ValueError("unsupported query or KV tile for the selected layout")
    if reuse_value_sums and (paged is None or not pv_int8):
        raise ValueError("value sums are used only by paged attention with INT8 PV")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("the output must have FP16, BF16 or FP32 dtype")
    if (device.type == "cuda" and paged is not None and batch == 1 and is_kunlun_backend()
            and q.bits == 8 and q.width == v.width == 128 and not pv_int8 and not log2
            and not staged_kv and not musa_tme and not v.page_transposed
            and not ordered_pages and value_head_scales is None and not fold_value_scale):
        from .kunlun_attention import paged_attention

        table, lengths, _ = paged
        return paged_attention(q, k, v, table, lengths, queries=queries, keys=keys, causal=causal,
                               softmax_scale=softmax_scale, output_dtype=output_dtype, out=out)
    k, v = contiguous_paged_scales(k), contiguous_paged_scales(v)
    if keys_per_split is None:
        keys_per_split = 1024 if queries <= 4 else triton.cdiv(keys, block_keys) * block_keys
    if keys_per_split < block_keys or keys_per_split % block_keys:
        raise ValueError("keys_per_split must be a positive multiple of block_keys")
    splits = triton.cdiv(keys, keys_per_split)
    if prefill_accumulator in ('fixed-probe', 'guarded') and splits != 1:
        raise ValueError('fixed-anchor Prefill requires a single KV segment')
    query_width, value_width = q.width, v.width
    shape = (*q.codes.shape[:-1], value_width)
    if out is None:
        out = torch.empty(shape, device=device, dtype=output_dtype)
    elif (out.shape != shape or out.dtype != output_dtype or out.device != device or not out.is_contiguous()):
        raise ValueError("out must match the requested shape, dtype, device and row-major layout")
    output_rows = out.numel() // value_width
    if output_rows == 0:
        return out

    on_npu = device.type == "npu"
    headwise = value_head_scales is not None
    mixed_shape = (batch, heads, kv_heads, queries) == (1, 16, 2, 8192)
    if (
        on_npu and paged is not None and not staged_kv and not ordered_pages and not reuse_value_sums and not fold_value_scale
        and num_stages is None and query_head_group == 1
        and causal and (headwise or (not log2 and pv_int8))
        and q.bits == 8 and q.width == v.width == 128 and output_dtype in (torch.float16, torch.bfloat16)
        and mixed_shape and (8192 <= keys <= 32768 if headwise else keys == 32768)
        and q.codes.shape[0] == queries and splits == 1 and out.data_ptr() % 64 == 0
        and block_queries == 64 and block_keys == k.codes.shape[1] == 128
        and (softmax_scale is None or softmax_scale == 128 ** -0.5)
        and torch.npu.get_device_name(device) == "Ascend910_9382"
    ):
        from .attention_ascend import npu_paged_prefill

        table, lengths, offsets = paged
        # Keep invalid 64-bit page IDs from wrapping before the mixed kernel.
        if table.dtype == torch.int64:
            valid = (table >= 0) & (table < k.codes.shape[0])
            table = torch.where(valid, table, -1).to(torch.int32)
        if lengths.dtype == torch.int64:
            lengths = lengths.clamp(0, keys).to(torch.int32)
        if offsets.dtype == torch.int64:
            offsets = offsets.clamp(-1, q.codes.shape[0] + 1).to(torch.int32)
        if k.codes.shape[0] > triton.cdiv(keys, block_keys) * batch:
            from .cache import materialize_active_kv

            q, k, v, table = materialize_active_kv(q, k, v, table, lengths, keys)
        return npu_paged_prefill(q, k, v, table, lengths, offsets, queries, keys, out,
                                 value_head_scales=value_head_scales, pv_int8=pv_int8, log2=log2,
                                 running_max=running_max, paired_pv=paired_pv, carry_pv=carry_pv)
    if headwise and not fold_value_scale:
        raise ValueError("fixed value head scales require the Ascend910_9382 Q64xK128 long prefill path")
    if on_npu and paged is None and q.bits == 4:
        # Match the NPU packed load tiles while retaining the original scale and output width.
        q, k, v = (_pad_dense_packed_rows(rows) for rows in (q, k, v))
    target, out_stride = out, v.width
    if on_npu:
        # Store complete 64-byte blocks so adjacent programs cannot overlap a tail write.
        alignment = 64 // out.element_size()
        out_stride = triton.cdiv(v.width, alignment) * alignment
        if out_stride != value_width or out.data_ptr() % 64:
            target = torch.empty((output_rows, out_stride), device=device, dtype=output_dtype)

    partial = row_max = row_sum = target
    partial_stride = out_stride
    merge_queries = 1 if paged is not None else queries
    if splits > 1:
        partial_stride = triton.cdiv(v.width, 16) * 16 if on_npu else v.width
        partial = torch.empty((output_rows // merge_queries, splits, merge_queries, partial_stride),
                              device=device, dtype=torch.float32)
        row_max = torch.empty(partial.shape[:-1], device=device, dtype=torch.float32)
        row_sum = torch.empty_like(row_max)

    scale = query_width ** -0.5 if softmax_scale is None else softmax_scale
    scale_log2 = scale * math.log2(math.e)
    block_d = max(32, triton.next_power_of_2(q.width))
    block_v = max(32, triton.next_power_of_2(v.width))
    group_decode = grouped_decode and queries == 1 and heads > kv_heads
    grid_rows = heads // kv_heads if group_decode else queries * query_head_group
    grid_heads = batch * (kv_heads if group_decode else heads // query_head_group)
    if paged is None:
        table, lengths, offsets = (q.codes,) * 3
        pages = page_size = table_stride = total_query_tokens = 0
    else:
        table, lengths, offsets = paged
        pages, page_size = k.codes.shape[:2]
        table_stride = table.stride(0)
        total_query_tokens = q.codes.shape[0]
    # Keep the INT8 dot products on the vector cores for the measured long decode layout.
    vector_decode = (on_npu and group_decode and q.bits == 8 and pv_int8 and not log2
                     and not reuse_value_sums and not ordered_pages and heads == 16 and kv_heads == 2
                     and q.width == v.width == 128 and page_size == 128 and block_queries == 16
                     and block_keys == 32 and keys_per_split == 512 and keys >= 32768)
    if vector_decode:
        block_queries = 4
    value_sums = row_sum
    direct_nibbles = on_npu
    if reuse_value_sums:
        tiles = triton.cdiv(keys, block_keys)
        value_sums = torch.empty((batch * kv_heads, tiles, v.width), dtype=torch.int32, device=device)
        _paged_value_sums[(tiles, batch * kv_heads, 1)](
            v.codes, table, lengths, value_sums, keys, kv_heads, v.width, v.codes.shape[-1],
            q.bits == 4, page_size, pages, v.codes.stride(0), table_stride, tiles, block_keys, block_v,
            direct_nibbles, num_warps=4,
        )

    k_scales, v_scales = k.scales, v.scales
    head_major_scales = (on_npu and paged is not None and not ordered_pages and q.bits == 8 and pv_int8
                         and queries >= 1024 and kv_heads > 1 and block_queries == 64
                         and page_size == block_keys == 128)
    if head_major_scales:
        # Read each head's scale tile contiguously on the wide prefill path.
        k_scales = k_scales.transpose(1, 2).contiguous()
        v_scales = v_scales.transpose(1, 2).contiguous()
    if fold_value_scale:
        v_scales = value_head_scales

    page_tiles = (device.type == "cuda" and transpose_value_pages and page_size % block_keys == 0
                  and q.width == block_d and v.width == block_v)
    value_codes = v.codes
    load_transposed_values = transpose_value_pages or v.page_transposed
    if transpose_value_pages:
        value_pages = v.codes.permute(0, 2, 3, 1)
        if page_tiles:
            # Cast each page once before the tiled FP16 PV loop consumes it.
            value_codes = value_pages.to(dtype=torch.float16, memory_format=torch.contiguous_format)
        else:
            value_codes = value_pages.contiguous()
    k_tme_desc = v_tme_desc = q_tme_desc = None
    tme_prefill = queries > 1 and splits == 1 and block_queries == 32
    tme_decode = group_decode and block_queries == 16 and keys_per_split == 512
    if (musa_tme and device.type == "musa" and paged is not None and causal
            and q.bits == 8 and not pv_int8 and not log2 and not ordered_pages and not transpose_value_pages
            and not fold_value_scale and (not v.page_transposed or tme_prefill)
            and (tme_prefill or tme_decode) and page_size == block_keys == 64
            and query_width == value_width == 128 and num_warps == 4 and query_head_group == 1):
        k_tme_desc, v_tme_desc, value_codes = _musa_kv_descriptors(
            k.codes, value_codes, v_scales, dequantize_v=tme_prefill, value_transposed=v.page_transposed,
        )
        if v_tme_desc is not None:
            load_transposed_values = False
    if (tme_prefill and k_tme_desc is not None and q.codes.is_contiguous()
            and total_query_tokens % block_queries == 0 and q.codes.data_ptr() % 16 == 0):
        from triton.tools.tensor_descriptor import TensorDescriptor

        row_width = heads * query_width
        q_tme_desc = TensorDescriptor(q.codes, [total_query_tokens, row_width], [row_width, 1],
                                      [block_queries, query_width])
    query_data, query_scales = q.codes, q.scales
    key_codes = k.codes
    staged_capacity = 0
    packed_query = staged_kv and (query_head_group > 1 or prefill_affine_query)
    if staged_kv:
        from .prefill_layout import stage_prefill_pages

        key_codes, value_codes, k_scales, staged_capacity = stage_prefill_pages(
            k, v, table, lengths, keys, block_keys, tiled_values=prefill_value_tiled,
            row_major_values=prefill_row_major_value,
        )
        if packed_query:
            groups = heads // query_head_group
            query_data = q.codes.view(total_query_tokens, groups, query_head_group, query_width)
            query_data = query_data.permute(1, 0, 2, 3).contiguous()
            query_scales = q.scales.view(total_query_tokens, groups, query_head_group)
            query_scales = query_scales.permute(1, 0, 2).contiguous()
        if prefill_layout == 'staged-tme':
            from triton.tools.tensor_descriptor import TensorDescriptor

            k_tme_desc = TensorDescriptor(key_codes, list(key_codes.shape), list(key_codes.stride()),
                                          [block_keys, query_width])
            v_tme_desc = TensorDescriptor(value_codes, list(value_codes.shape), list(value_codes.stride()),
                                          [value_width, block_keys])
            if not packed_query and q.codes.is_contiguous() and total_query_tokens % block_queries == 0:
                row_width = heads * query_width
                q_tme_desc = TensorDescriptor(q.codes, [total_query_tokens, row_width], [row_width, 1],
                                              [block_queries, query_width])
    stages = num_stages if num_stages is not None else (1 if k_tme_desc is not None or block_queries >= 128 else 2)
    options = {"num_warps": num_warps, "num_stages": stages}
    if prefill_pipeline:
        options.update(enable_dynamic_cv_pipeline=True)
    grid = (triton.cdiv(grid_rows, block_queries), grid_heads, splits)
    launch = _attention[grid]
    operands = (
        query_data, key_codes, value_codes, query_scales, k_scales, v_scales, partial, row_max, row_sum,
        table, lengths, offsets, value_sums,
        queries, keys, heads, kv_heads, q.width, v.width, q.codes.shape[-1], v.codes.shape[-1], partial_stride,
        scale_log2, causal, start, q.bits == 4, log2, pv_int8, group_decode,
        paged is not None, page_size, pages, table_stride,
        key_codes.stride(0), value_codes.stride(0), k_scales.stride(0), v_scales.stride(0),
        total_query_tokens, splits, keys_per_split,
        block_queries, block_keys, block_d, block_v, reuse_value_sums, ordered_pages, direct_nibbles, vector_decode,
        head_major_scales, fold_value_scale, load_transposed_values, page_tiles, query_head_group,
        k_tme_desc, v_tme_desc, k_tme_desc is not None, q_tme_desc, q_tme_desc is not None,
        staged_kv, staged_capacity, packed_query, prefill_layout == 'staged-reverse',
        prefill_value_tiled, prefill_split_causal, prefill_accumulator == 'outer',
    )
    if prefill_accumulator == 'guarded':
        flag_stride = 16 if on_npu else 1
        flags = torch.empty((grid[0], grid[1], flag_stride), dtype=torch.int32, device=device)
        full = None
        if prefill_full_prefix:
            from .prefill_layout import complete_geometry

            full = complete_geometry(table, lengths, offsets, keys, queries, page_size, pages)
        launch(*operands, True, flags, 1, flag_stride, prefill_block_io, full, prefill_full_prefix,
               ROW_MAJOR_VALUE=prefill_row_major_value, AFFINE_QUERY=prefill_affine_query, **options)
        launch(*operands, False, flags, 2, flag_stride, prefill_block_io,
               ROW_MAJOR_VALUE=prefill_row_major_value, AFFINE_QUERY=prefill_affine_query, **options)
        if prefill_resources is not None:
            prefill_resources["guard_flags"] = flags
    else:
        launch(*operands, prefill_accumulator == 'fixed-probe', None, 0, 1, prefill_block_io,
               ROW_MAJOR_VALUE=prefill_row_major_value, AFFINE_QUERY=prefill_affine_query, **options)
    if splits > 1:
        for first_row, programs in program_ranges(output_rows, on_npu):
            _merge_attention[(programs, 1, 1)](
                partial, row_max, row_sum, target, first_row, merge_queries, v.width, partial_stride, out_stride,
                splits, triton.next_power_of_2(splits), block_v, log2,
            )
    if target is not out:
        out.view(output_rows, value_width).copy_(target[:, :value_width])
    return out
