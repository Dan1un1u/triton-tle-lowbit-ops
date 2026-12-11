"""GPU kernels for dense and paged Attention."""

import triton
import triton.language as tl

from lowbit_ops.quantization.kernel_utils import exp_weight, load_codes, load_packed_matrix
from .tiles import _paged_location, _load_value_tile, _load_page_tile, _staged_value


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
