"""Paged FP16 PV with a 64-row full prefix and a separate causal boundary."""

import torch
from prepare_kv import buffers as kv_buffers, run as prepare_kv
from prepare_epilogue_pages import run as prepare_kv_with_plan
import triton
import triton.language as tl
from triton.experimental.tle import language as tle
from triton.language.extra.cann import extension as cv

from .attention_ascend import _query_address, _query_tile, finish_contiguous


@triton.jit
def _page(table, index, TABLE_PAGES: tl.constexpr, PHYSICAL: tl.constexpr):
    if TABLE_PAGES % 2:
        raw = tl.load(table + tl.minimum(index, TABLE_PAGES - 1))
    else:
        raw = tl.load(table + index)
    valid = (raw >= 0) & (raw < PHYSICAL) & (index < TABLE_PAGES)
    return tl.where(valid, raw, 0).to(tl.int32), valid


@triton.jit
def _pair_weights(score, probabilities, qs, ks0, ks1, rows, col, old_max,
                  mapped0, mapped1, query_tile, count, base, pair,
                  PREFIX: tl.constexpr):
    offset = rows[:, None] * 128 + col[None, :]
    scale0 = tl.load(ks0 + col)
    scale1 = tl.load(ks1 + col)
    if PREFIX:
        scale0 = tl.where(mapped0, scale0, 0.0)
        scale1 = tl.where(mapped1, scale1, 0.0)
    left = tle.load(score + offset, is_async=False).to(tl.float32)
    right = tle.load(score + 16384 + offset, is_async=False).to(tl.float32)
    left *= qs[:, None] * scale0[None, :]
    right *= qs[:, None] * scale1[None, :]
    if not PREFIX:
        q = query_tile + rows // 2
        last = base + q
        k = pair * 256 + col
        left = tl.where(mapped0 & (q[:, None] < count) & (k[None, :] <= last[:, None]),
                        left, -float("inf"))
        right = tl.where(mapped1 & (q[:, None] < count) & (k[None, :] + 128 <= last[:, None]),
                         right, -float("inf"))
    peak0 = tl.max(left, axis=1)
    peak1 = tl.max(right, axis=1)
    if PREFIX:
        peak0 = tl.where(mapped0, peak0, -float("inf"))
        peak1 = tl.where(mapped1, peak1, -float("inf"))
    maximum = tl.maximum(old_max, tl.maximum(peak0, peak1))
    safe = tl.where(maximum == -float("inf"), 0.0, maximum)
    if PREFIX:
        anchor0 = tl.where(mapped0, safe, float("inf"))
        anchor1 = tl.where(mapped1, safe, float("inf"))
    else:
        anchor0, anchor1 = safe, safe
    p_offset = rows[:, None] * 256 + col[None, :]
    weight0 = tl.exp(left - anchor0[:, None])
    tl.store(probabilities + p_offset, weight0.to(tl.float16))
    denom0 = tl.sum(weight0, axis=1)
    weight1 = tl.exp(right - anchor1[:, None])
    tl.store(probabilities + p_offset + 128, weight1.to(tl.float16))
    denom1 = tl.sum(weight1, axis=1)
    return maximum, denom0 + denom1, tl.exp(old_max - safe)


@triton.jit
def _merge_pair(products, rows, cols, values, denominator, past_weight, pair_den):
    offsets = rows[:, None] * 128 + cols[None, :]
    pv = tle.load(products + offsets, is_async=False)
    return tl.fma(values, past_weight[:, None], pv), tl.fma(denominator, past_weight, pair_den)


@triton.jit(do_not_specialize=["first_tile"])
def token_prefill_pairs(
    query, key, value, q_scale, k_scale, tables, lengths, query_offsets,
    scores, probabilities, products, anchor_out, den_out, num_out, prefix_flags, first_tile,
    TILES: tl.constexpr, WORKSPACE_TILES: tl.constexpr, MAX_QUERY: tl.constexpr,
    MAX_KEYS: tl.constexpr, TOKENS: tl.constexpr, HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
    PHYSICAL_PAGES: tl.constexpr, TABLE_STRIDE: tl.constexpr, TABLE_PAGES: tl.constexpr, MAX_PAIRS: tl.constexpr,
    QK_SCALE: tl.constexpr, VECTOR_ROWS: tl.constexpr, PREFIX: tl.constexpr, STATE_TASKS: tl.constexpr,
    JOINED: tl.constexpr = False,
):
    local_tile, group = tl.program_id(0), tl.program_id(1)
    block = local_tile + first_tile
    groups: tl.constexpr = HEADS // 2
    batch = group // groups
    kv_head = (group % groups) * 2 // (HEADS // KV_HEADS)
    task = (group * TILES + block).to(tl.int64)
    slot_task = (group * WORKSPACE_TILES + local_tile).to(tl.int64)
    unused_first, count, q0 = _query_tile(query_offsets, block, batch, MAX_QUERY, TOKENS)
    length = tl.minimum(tl.maximum(tl.load(lengths + batch), 0), MAX_KEYS)
    base = length - count
    active = (q0 < count) & (base >= 0)
    total_pairs = tl.where(active, tl.cdiv(tl.minimum(length, base + q0 + 64), 256), 0)
    full = tl.minimum(total_pairs, tl.maximum((base + q0 + 1) // 256, 0))
    full = tl.where(q0 + 64 <= count, full, 0)
    if PREFIX:
        first_pair, pairs = 0, full
    else:
        first_pair, pairs = full, total_pairs - full
    prefix_task = task
    read_prefix = True
    compute_tail = True
    if prefix_flags is not None:
        accepted0 = tl.load(prefix_flags + 2 * task)
        accepted1 = tl.load(prefix_flags + 2 * task + 1)
        use_carried = (accepted0 != 0) & (accepted1 != 0)
        if PREFIX:
            pairs = tl.where(use_carried, 0, pairs)
        elif JOINED:
            first_pair = 0
            pairs = total_pairs
            read_prefix = False
            compute_tail = ~use_carried
        else:
            prefix_task = tl.where(use_carried, task, task + STATE_TASKS)
    table = tables + batch * TABLE_STRIDE
    qk_base = scores + slot_task * (4 * 16384)
    p_base = probabilities + slot_task * (4 * 16384)
    pv_base = products + slot_task * (4 * 16384)
    col = tl.arange(0, 128)

    with cv.scope(core_mode="cube"):
        if compute_tail:
            square = col[:, None] * 128 + col[None, :]
            wide = tl.arange(0, 256)
            q = tle.load(query + task * 16384 + square, is_async=False)
            for step in range(pairs + 1):
                if step < pairs:
                    logical_pair = first_pair + step
                    page0, unused_mapped0 = _page(table, logical_pair * 2, TABLE_PAGES, PHYSICAL_PAGES)
                    page1, unused_mapped1 = _page(table, logical_pair * 2 + 1, TABLE_PAGES, PHYSICAL_PAGES)
                    key0 = tle.load(key + (page0.to(tl.int64) * KV_HEADS + kv_head) * 16384 + square, is_async=False)
                    score = qk_base + (step & 1) * 32768
                    tl.store(score + square, tl.dot(q, tl.trans(key0), out_dtype=tl.int32))
                    key1 = tle.load(key + (page1.to(tl.int64) * KV_HEADS + kv_head) * 16384 + square, is_async=False)
                    tl.store(score + square + 16384, tl.dot(q, tl.trans(key1), out_dtype=tl.int32))
                    if (step & 1) == 0:
                        cv.sync_block_set("cube", "vector", 4, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                    else:
                        cv.sync_block_set("cube", "vector", 5, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                if step > 0:
                    prior = step - 1
                    slot = prior & 1
                    v_ptr = value + ((batch * KV_HEADS + kv_head) * MAX_PAIRS + first_pair + prior) * 32768
                    p_ptr = p_base + slot * 32768
                    product = pv_base + (prior & 3) * 16384
                    pair_v = tle.load(v_ptr + wide[:, None] * 128 + col[None, :], is_async=False)
                    if slot == 0:
                        cv.sync_block_wait("vector", "cube", 8, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                    else:
                        cv.sync_block_wait("vector", "cube", 11, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                    pair_p = tle.load(p_ptr + col[:, None] * 256 + wide[None, :], is_async=False)
                    tl.store(product + square, tl.dot(pair_p, pair_v, out_dtype=tl.float32))
                    if step >= pairs - 1:
                        if slot == 0:
                            cv.sync_block_set("cube", "vector", 9, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                        else:
                            cv.sync_block_set("cube", "vector", 10, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)

    with cv.scope(core_mode="vector"):
        if compute_tail:
            rows = cv.sub_vec_id().to(tl.int32) * 64 + tl.arange(0, VECTOR_ROWS)
            qs = tl.load(q_scale + task * 128 + rows) * QK_SCALE
            zero = tl.zeros((VECTOR_ROWS,), tl.float32)
            if PREFIX:
                anchor = tl.full((VECTOR_ROWS,), -float("inf"), tl.float32)
                den = zero
                accum = tl.zeros((VECTOR_ROWS, 128), tl.float32)
            elif JOINED:
                anchor = tl.load(anchor_out + prefix_task * 128 + rows, mask=read_prefix, other=-float("inf"))
                den = tl.load(den_out + prefix_task * 128 + rows, mask=read_prefix, other=0)
                accum = tle.load(num_out + prefix_task * 16384 + rows[:, None] * 128 + col[None, :],
                                 mask=read_prefix, other=0, is_async=False)
            else:
                anchor = tl.load(anchor_out + prefix_task * 128 + rows)
                den = tl.load(den_out + prefix_task * 128 + rows)
                accum = tle.load(num_out + prefix_task * 16384 + rows[:, None] * 128 + col[None, :], is_async=False)
            past_even, past_odd, den_even, den_odd = zero, zero, zero, zero
            if VECTOR_ROWS == 32:
                upper = rows + 32
                qs_upper = tl.load(q_scale + task * 128 + upper) * QK_SCALE
                if PREFIX:
                    anchor_upper, den_upper, accum_upper = anchor, den, accum
                elif JOINED:
                    anchor_upper = tl.load(anchor_out + prefix_task * 128 + upper, mask=read_prefix,
                                           other=-float("inf"))
                    den_upper = tl.load(den_out + prefix_task * 128 + upper, mask=read_prefix, other=0)
                    accum_upper = tle.load(num_out + prefix_task * 16384 + upper[:, None] * 128 + col[None, :],
                                           mask=read_prefix, other=0, is_async=False)
                else:
                    anchor_upper = tl.load(anchor_out + prefix_task * 128 + upper)
                    den_upper = tl.load(den_out + prefix_task * 128 + upper)
                    accum_upper = tle.load(num_out + prefix_task * 16384 + upper[:, None] * 128 + col[None, :], is_async=False)
                past_even_upper, past_odd_upper, den_even_upper, den_odd_upper = zero, zero, zero, zero

            for step in range(pairs + 2):
                slot = step & 1
                new_den, new_past = zero, zero
                if VECTOR_ROWS == 32:
                    new_den_upper, new_past_upper = zero, zero
                if step < pairs:
                    if slot == 0:
                        cv.sync_block_wait("cube", "vector", 4, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                    else:
                        cv.sync_block_wait("cube", "vector", 5, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                    logical_pair = first_pair + step
                    page0, mapped0 = _page(table, logical_pair * 2, TABLE_PAGES, PHYSICAL_PAGES)
                    page1, mapped1 = _page(table, logical_pair * 2 + 1, TABLE_PAGES, PHYSICAL_PAGES)
                    ks0 = k_scale + (page0 * KV_HEADS + kv_head) * 128
                    ks1 = k_scale + (page1 * KV_HEADS + kv_head) * 128
                    src = qk_base + slot * 32768
                    dst = p_base + slot * 32768
                    anchor, new_den, new_past = _pair_weights(
                        src, dst, qs, ks0, ks1, rows, col, anchor, mapped0, mapped1, q0, count, base, logical_pair,
                        PREFIX,
                    )
                    if VECTOR_ROWS == 32:
                        anchor_upper, new_den_upper, new_past_upper = _pair_weights(
                            src, dst, qs_upper, ks0, ks1, upper, col, anchor_upper,
                            mapped0, mapped1, q0, count, base, logical_pair, PREFIX,
                        )
                    if slot == 0:
                        cv.sync_block_set("vector", "cube", 8, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                    else:
                        cv.sync_block_set("vector", "cube", 11, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                if step >= 2:
                    # The QK-ready event follows the FIX write of PV from two steps earlier.
                    if step >= pairs:
                        if slot == 0:
                            cv.sync_block_wait("cube", "vector", 9, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                        else:
                            cv.sync_block_wait("cube", "vector", 10, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                    product = pv_base + ((step - 2) & 3) * 16384
                    accum, den = _merge_pair(product, rows, col, accum, den,
                                             tl.where(slot == 0, past_even, past_odd),
                                             tl.where(slot == 0, den_even, den_odd))
                    if VECTOR_ROWS == 32:
                        accum_upper, den_upper = _merge_pair(
                            product, upper, col, accum_upper, den_upper,
                            tl.where(slot == 0, past_even_upper, past_odd_upper),
                            tl.where(slot == 0, den_even_upper, den_odd_upper),
                        )
                if slot == 0:
                    past_even, den_even = new_past, new_den
                    if VECTOR_ROWS == 32:
                        past_even_upper, den_even_upper = new_past_upper, new_den_upper
                else:
                    past_odd, den_odd = new_past, new_den
                    if VECTOR_ROWS == 32:
                        past_odd_upper, den_odd_upper = new_past_upper, new_den_upper
            if PREFIX:
                tl.store(anchor_out + task * 128 + rows, anchor)
            tl.store(den_out + task * 128 + rows, den)
            tl.store(num_out + task * 16384 + rows[:, None] * 128 + col[None, :], accum)
            if VECTOR_ROWS == 32:
                if PREFIX:
                    tl.store(anchor_out + task * 128 + upper, anchor_upper)
                tl.store(den_out + task * 128 + upper, den_upper)
                tl.store(num_out + task * 16384 + upper[:, None] * 128 + col[None, :], accum_upper)



@triton.jit
def mark_fallback_groups(flags, enabled, TASKS: tl.constexpr, SPAN: tl.constexpr, LANES: tl.constexpr):
    lane = tl.arange(0, LANES)
    worker = tl.program_id(0)
    task = worker * SPAN + lane
    valid = (lane < SPAN) & (task < TASKS)
    left = tl.load(flags + 2 * task, valid, other=1)
    right = tl.load(flags + 2 * task + 1, valid, other=1)
    rejected = (left == 0) | (right == 0)
    tl.store(enabled + worker, tl.max(rejected.to(tl.int32), axis=0))


@triton.jit(do_not_specialize=["first_tile"])
def token_prefill_grouped(
    enabled,
    query, key, value, q_scale, k_scale, tables, lengths, query_offsets,
    scores, probabilities, products, anchor_out, den_out, num_out, prefix_flags, first_tile,
    TILES: tl.constexpr, WORKSPACE_TILES: tl.constexpr, MAX_QUERY: tl.constexpr,
    MAX_KEYS: tl.constexpr, TOKENS: tl.constexpr, HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
    PHYSICAL_PAGES: tl.constexpr, TABLE_STRIDE: tl.constexpr, TABLE_PAGES: tl.constexpr, MAX_PAIRS: tl.constexpr,
    QK_SCALE: tl.constexpr, VECTOR_ROWS: tl.constexpr, PREFIX: tl.constexpr, STATE_TASKS: tl.constexpr,
    JOINED: tl.constexpr, SPAN: tl.constexpr,
):
    worker = tl.program_id(0)
    start = worker * SPAN
    stop = tl.minimum(start + SPAN, STATE_TASKS)
    if tl.load(enabled + worker) != 0:
        for logical in range(start, stop):
            local_tile = logical % TILES
            group = logical // TILES
            left = tl.load(prefix_flags + 2 * logical)
            right = tl.load(prefix_flags + 2 * logical + 1)
            if (left == 0) | (right == 0):
                block = local_tile + first_tile
                groups: tl.constexpr = HEADS // 2
                batch = group // groups
                kv_head = (group % groups) * 2 // (HEADS // KV_HEADS)
                task = (group * TILES + block).to(tl.int64)
                slot_task = (group * WORKSPACE_TILES + local_tile).to(tl.int64)
                unused_first, count, q0 = _query_tile(query_offsets, block, batch, MAX_QUERY, TOKENS)
                length = tl.minimum(tl.maximum(tl.load(lengths + batch), 0), MAX_KEYS)
                base = length - count
                active = (q0 < count) & (base >= 0)
                total_pairs = tl.where(active, tl.cdiv(tl.minimum(length, base + q0 + 64), 256), 0)
                full = tl.minimum(total_pairs, tl.maximum((base + q0 + 1) // 256, 0))
                full = tl.where(q0 + 64 <= count, full, 0)
                if PREFIX:
                    first_pair, pairs = 0, full
                else:
                    first_pair, pairs = full, total_pairs - full
                prefix_task = task
                read_prefix = True
                compute_tail = True
                if prefix_flags is not None:
                    accepted0 = tl.load(prefix_flags + 2 * task)
                    accepted1 = tl.load(prefix_flags + 2 * task + 1)
                    use_carried = (accepted0 != 0) & (accepted1 != 0)
                    if PREFIX:
                        pairs = tl.where(use_carried, 0, pairs)
                    elif JOINED:
                        first_pair = 0
                        pairs = total_pairs
                        read_prefix = False
                        compute_tail = ~use_carried
                    else:
                        prefix_task = tl.where(use_carried, task, task + STATE_TASKS)
                table = tables + batch * TABLE_STRIDE
                qk_base = scores + slot_task * (4 * 16384)
                p_base = probabilities + slot_task * (4 * 16384)
                pv_base = products + slot_task * (4 * 16384)
                col = tl.arange(0, 128)

                with cv.scope(core_mode="cube"):
                    if compute_tail:
                        square = col[:, None] * 128 + col[None, :]
                        wide = tl.arange(0, 256)
                        q = tle.load(query + task * 16384 + square, is_async=False)
                        for step in range(pairs + 1):
                            if step < pairs:
                                logical_pair = first_pair + step
                                page0, unused_mapped0 = _page(table, logical_pair * 2, TABLE_PAGES, PHYSICAL_PAGES)
                                page1, unused_mapped1 = _page(table, logical_pair * 2 + 1, TABLE_PAGES, PHYSICAL_PAGES)
                                key0 = tle.load(key + (page0.to(tl.int64) * KV_HEADS + kv_head) * 16384 + square, is_async=False)
                                score = qk_base + (step & 1) * 32768
                                tl.store(score + square, tl.dot(q, tl.trans(key0), out_dtype=tl.int32))
                                key1 = tle.load(key + (page1.to(tl.int64) * KV_HEADS + kv_head) * 16384 + square, is_async=False)
                                tl.store(score + square + 16384, tl.dot(q, tl.trans(key1), out_dtype=tl.int32))
                                if (step & 1) == 0:
                                    cv.sync_block_set("cube", "vector", 4, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                else:
                                    cv.sync_block_set("cube", "vector", 5, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                            if step > 0:
                                prior = step - 1
                                slot = prior & 1
                                v_ptr = value + ((batch * KV_HEADS + kv_head) * MAX_PAIRS + first_pair + prior) * 32768
                                p_ptr = p_base + slot * 32768
                                product = pv_base + (prior & 3) * 16384
                                pair_v = tle.load(v_ptr + wide[:, None] * 128 + col[None, :], is_async=False)
                                if slot == 0:
                                    cv.sync_block_wait("vector", "cube", 8, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                                else:
                                    cv.sync_block_wait("vector", "cube", 11, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                                pair_p = tle.load(p_ptr + col[:, None] * 256 + wide[None, :], is_async=False)
                                tl.store(product + square, tl.dot(pair_p, pair_v, out_dtype=tl.float32))
                                if step >= pairs - 1:
                                    if slot == 0:
                                        cv.sync_block_set("cube", "vector", 9, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                    else:
                                        cv.sync_block_set("cube", "vector", 10, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)

                with cv.scope(core_mode="vector"):
                    if compute_tail:
                        rows = cv.sub_vec_id().to(tl.int32) * 64 + tl.arange(0, VECTOR_ROWS)
                        qs = tl.load(q_scale + task * 128 + rows) * QK_SCALE
                        zero = tl.zeros((VECTOR_ROWS,), tl.float32)
                        if PREFIX:
                            anchor = tl.full((VECTOR_ROWS,), -float("inf"), tl.float32)
                            den = zero
                            accum = tl.zeros((VECTOR_ROWS, 128), tl.float32)
                        elif JOINED:
                            anchor = tl.load(anchor_out + prefix_task * 128 + rows, mask=read_prefix, other=-float("inf"))
                            den = tl.load(den_out + prefix_task * 128 + rows, mask=read_prefix, other=0)
                            accum = tle.load(num_out + prefix_task * 16384 + rows[:, None] * 128 + col[None, :],
                                             mask=read_prefix, other=0, is_async=False)
                        else:
                            anchor = tl.load(anchor_out + prefix_task * 128 + rows)
                            den = tl.load(den_out + prefix_task * 128 + rows)
                            accum = tle.load(num_out + prefix_task * 16384 + rows[:, None] * 128 + col[None, :], is_async=False)
                        past_even, past_odd, den_even, den_odd = zero, zero, zero, zero
                        if VECTOR_ROWS == 32:
                            upper = rows + 32
                            qs_upper = tl.load(q_scale + task * 128 + upper) * QK_SCALE
                            if PREFIX:
                                anchor_upper, den_upper, accum_upper = anchor, den, accum
                            elif JOINED:
                                anchor_upper = tl.load(anchor_out + prefix_task * 128 + upper, mask=read_prefix,
                                                       other=-float("inf"))
                                den_upper = tl.load(den_out + prefix_task * 128 + upper, mask=read_prefix, other=0)
                                accum_upper = tle.load(num_out + prefix_task * 16384 + upper[:, None] * 128 + col[None, :],
                                                       mask=read_prefix, other=0, is_async=False)
                            else:
                                anchor_upper = tl.load(anchor_out + prefix_task * 128 + upper)
                                den_upper = tl.load(den_out + prefix_task * 128 + upper)
                                accum_upper = tle.load(num_out + prefix_task * 16384 + upper[:, None] * 128 + col[None, :], is_async=False)
                            past_even_upper, past_odd_upper, den_even_upper, den_odd_upper = zero, zero, zero, zero

                        for step in range(pairs + 2):
                            slot = step & 1
                            new_den, new_past = zero, zero
                            if VECTOR_ROWS == 32:
                                new_den_upper, new_past_upper = zero, zero
                            if step < pairs:
                                if slot == 0:
                                    cv.sync_block_wait("cube", "vector", 4, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                else:
                                    cv.sync_block_wait("cube", "vector", 5, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                logical_pair = first_pair + step
                                page0, mapped0 = _page(table, logical_pair * 2, TABLE_PAGES, PHYSICAL_PAGES)
                                page1, mapped1 = _page(table, logical_pair * 2 + 1, TABLE_PAGES, PHYSICAL_PAGES)
                                ks0 = k_scale + (page0 * KV_HEADS + kv_head) * 128
                                ks1 = k_scale + (page1 * KV_HEADS + kv_head) * 128
                                src = qk_base + slot * 32768
                                dst = p_base + slot * 32768
                                anchor, new_den, new_past = _pair_weights(
                                    src, dst, qs, ks0, ks1, rows, col, anchor, mapped0, mapped1, q0, count, base, logical_pair,
                                    PREFIX,
                                )
                                if VECTOR_ROWS == 32:
                                    anchor_upper, new_den_upper, new_past_upper = _pair_weights(
                                        src, dst, qs_upper, ks0, ks1, upper, col, anchor_upper,
                                        mapped0, mapped1, q0, count, base, logical_pair, PREFIX,
                                    )
                                if slot == 0:
                                    cv.sync_block_set("vector", "cube", 8, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                                else:
                                    cv.sync_block_set("vector", "cube", 11, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                            if step >= 2:
                                # The QK-ready event follows the FIX write of PV from two steps earlier.
                                if step >= pairs:
                                    if slot == 0:
                                        cv.sync_block_wait("cube", "vector", 9, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                    else:
                                        cv.sync_block_wait("cube", "vector", 10, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                product = pv_base + ((step - 2) & 3) * 16384
                                accum, den = _merge_pair(product, rows, col, accum, den,
                                                         tl.where(slot == 0, past_even, past_odd),
                                                         tl.where(slot == 0, den_even, den_odd))
                                if VECTOR_ROWS == 32:
                                    accum_upper, den_upper = _merge_pair(
                                        product, upper, col, accum_upper, den_upper,
                                        tl.where(slot == 0, past_even_upper, past_odd_upper),
                                        tl.where(slot == 0, den_even_upper, den_odd_upper),
                                    )
                            if slot == 0:
                                past_even, den_even = new_past, new_den
                                if VECTOR_ROWS == 32:
                                    past_even_upper, den_even_upper = new_past_upper, new_den_upper
                            else:
                                past_odd, den_odd = new_past, new_den
                                if VECTOR_ROWS == 32:
                                    past_odd_upper, den_odd_upper = new_past_upper, new_den_upper
                        if PREFIX:
                            tl.store(anchor_out + task * 128 + rows, anchor)
                        tl.store(den_out + task * 128 + rows, den)
                        tl.store(num_out + task * 16384 + rows[:, None] * 128 + col[None, :], accum)
                        if VECTOR_ROWS == 32:
                            if PREFIX:
                                tl.store(anchor_out + task * 128 + upper, anchor_upper)
                            tl.store(den_out + task * 128 + upper, den_upper)
                            tl.store(num_out + task * 16384 + upper[:, None] * 128 + col[None, :], accum_upper)

@triton.jit(do_not_specialize=["first_tile"])
def token_prefill_grouped_output(
    enabled, output, value_head_scales,
    query, key, value, q_scale, k_scale, tables, lengths, query_offsets,
    scores, probabilities, products, anchor_out, den_out, num_out, prefix_flags, first_tile,
    TILES: tl.constexpr, WORKSPACE_TILES: tl.constexpr, MAX_QUERY: tl.constexpr,
    MAX_KEYS: tl.constexpr, TOKENS: tl.constexpr, HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
    PHYSICAL_PAGES: tl.constexpr, TABLE_STRIDE: tl.constexpr, TABLE_PAGES: tl.constexpr, MAX_PAIRS: tl.constexpr,
    QK_SCALE: tl.constexpr, VECTOR_ROWS: tl.constexpr, PREFIX: tl.constexpr, STATE_TASKS: tl.constexpr,
    JOINED: tl.constexpr, SPAN: tl.constexpr,
):
    worker = tl.program_id(0)
    start = worker * SPAN
    stop = tl.minimum(start + SPAN, STATE_TASKS)
    if tl.load(enabled + worker) != 0:
        for logical in range(start, stop):
            local_tile = logical % TILES
            group = logical // TILES
            left = tl.load(prefix_flags + 2 * logical)
            right = tl.load(prefix_flags + 2 * logical + 1)
            if (left == 0) | (right == 0):
                block = local_tile + first_tile
                groups: tl.constexpr = HEADS // 2
                batch = group // groups
                kv_head = (group % groups) * 2 // (HEADS // KV_HEADS)
                task = (group * TILES + block).to(tl.int64)
                slot_task = (group * WORKSPACE_TILES + local_tile).to(tl.int64)
                unused_first, count, q0 = _query_tile(query_offsets, block, batch, MAX_QUERY, TOKENS)
                length = tl.minimum(tl.maximum(tl.load(lengths + batch), 0), MAX_KEYS)
                base = length - count
                active = (q0 < count) & (base >= 0)
                total_pairs = tl.where(active, tl.cdiv(tl.minimum(length, base + q0 + 64), 256), 0)
                full = tl.minimum(total_pairs, tl.maximum((base + q0 + 1) // 256, 0))
                full = tl.where(q0 + 64 <= count, full, 0)
                if PREFIX:
                    first_pair, pairs = 0, full
                else:
                    first_pair, pairs = full, total_pairs - full
                prefix_task = task
                read_prefix = True
                compute_tail = True
                if prefix_flags is not None:
                    accepted0 = tl.load(prefix_flags + 2 * task)
                    accepted1 = tl.load(prefix_flags + 2 * task + 1)
                    use_carried = (accepted0 != 0) & (accepted1 != 0)
                    if PREFIX:
                        pairs = tl.where(use_carried, 0, pairs)
                    elif JOINED:
                        first_pair = 0
                        pairs = total_pairs
                        read_prefix = False
                        compute_tail = ~use_carried
                    else:
                        prefix_task = tl.where(use_carried, task, task + STATE_TASKS)
                table = tables + batch * TABLE_STRIDE
                qk_base = scores + slot_task * (4 * 16384)
                p_base = probabilities + slot_task * (4 * 16384)
                pv_base = products + slot_task * (4 * 16384)
                col = tl.arange(0, 128)

                with cv.scope(core_mode="cube"):
                    if compute_tail:
                        square = col[:, None] * 128 + col[None, :]
                        wide = tl.arange(0, 256)
                        q = tle.load(query + task * 16384 + square, is_async=False)
                        for step in range(pairs + 1):
                            if step < pairs:
                                logical_pair = first_pair + step
                                page0, unused_mapped0 = _page(table, logical_pair * 2, TABLE_PAGES, PHYSICAL_PAGES)
                                page1, unused_mapped1 = _page(table, logical_pair * 2 + 1, TABLE_PAGES, PHYSICAL_PAGES)
                                key0 = tle.load(key + (page0.to(tl.int64) * KV_HEADS + kv_head) * 16384 + square, is_async=False)
                                score = qk_base + (step & 1) * 32768
                                tl.store(score + square, tl.dot(q, tl.trans(key0), out_dtype=tl.int32))
                                key1 = tle.load(key + (page1.to(tl.int64) * KV_HEADS + kv_head) * 16384 + square, is_async=False)
                                tl.store(score + square + 16384, tl.dot(q, tl.trans(key1), out_dtype=tl.int32))
                                if (step & 1) == 0:
                                    cv.sync_block_set("cube", "vector", 4, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                else:
                                    cv.sync_block_set("cube", "vector", 5, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                            if step > 0:
                                prior = step - 1
                                slot = prior & 1
                                v_ptr = value + ((batch * KV_HEADS + kv_head) * MAX_PAIRS + first_pair + prior) * 32768
                                p_ptr = p_base + slot * 32768
                                product = pv_base + (prior & 3) * 16384
                                pair_v = tle.load(v_ptr + wide[:, None] * 128 + col[None, :], is_async=False)
                                if slot == 0:
                                    cv.sync_block_wait("vector", "cube", 8, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                                else:
                                    cv.sync_block_wait("vector", "cube", 11, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                                pair_p = tle.load(p_ptr + col[:, None] * 256 + wide[None, :], is_async=False)
                                tl.store(product + square, tl.dot(pair_p, pair_v, out_dtype=tl.float32))
                                if step >= pairs - 1:
                                    if slot == 0:
                                        cv.sync_block_set("cube", "vector", 9, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                    else:
                                        cv.sync_block_set("cube", "vector", 10, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)

                with cv.scope(core_mode="vector"):
                    if compute_tail:
                        rows = cv.sub_vec_id().to(tl.int32) * 64 + tl.arange(0, VECTOR_ROWS)
                        qs = tl.load(q_scale + task * 128 + rows) * QK_SCALE
                        zero = tl.zeros((VECTOR_ROWS,), tl.float32)
                        if PREFIX:
                            anchor = tl.full((VECTOR_ROWS,), -float("inf"), tl.float32)
                            den = zero
                            accum = tl.zeros((VECTOR_ROWS, 128), tl.float32)
                        elif JOINED:
                            anchor = tl.load(anchor_out + prefix_task * 128 + rows, mask=read_prefix, other=-float("inf"))
                            den = tl.load(den_out + prefix_task * 128 + rows, mask=read_prefix, other=0)
                            accum = tle.load(num_out + prefix_task * 16384 + rows[:, None] * 128 + col[None, :],
                                             mask=read_prefix, other=0, is_async=False)
                        else:
                            anchor = tl.load(anchor_out + prefix_task * 128 + rows)
                            den = tl.load(den_out + prefix_task * 128 + rows)
                            accum = tle.load(num_out + prefix_task * 16384 + rows[:, None] * 128 + col[None, :], is_async=False)
                        past_even, past_odd, den_even, den_odd = zero, zero, zero, zero
                        if VECTOR_ROWS == 32:
                            upper = rows + 32
                            qs_upper = tl.load(q_scale + task * 128 + upper) * QK_SCALE
                            if PREFIX:
                                anchor_upper, den_upper, accum_upper = anchor, den, accum
                            elif JOINED:
                                anchor_upper = tl.load(anchor_out + prefix_task * 128 + upper, mask=read_prefix,
                                                       other=-float("inf"))
                                den_upper = tl.load(den_out + prefix_task * 128 + upper, mask=read_prefix, other=0)
                                accum_upper = tle.load(num_out + prefix_task * 16384 + upper[:, None] * 128 + col[None, :],
                                                       mask=read_prefix, other=0, is_async=False)
                            else:
                                anchor_upper = tl.load(anchor_out + prefix_task * 128 + upper)
                                den_upper = tl.load(den_out + prefix_task * 128 + upper)
                                accum_upper = tle.load(num_out + prefix_task * 16384 + upper[:, None] * 128 + col[None, :], is_async=False)
                            past_even_upper, past_odd_upper, den_even_upper, den_odd_upper = zero, zero, zero, zero

                        for step in range(pairs + 2):
                            slot = step & 1
                            new_den, new_past = zero, zero
                            if VECTOR_ROWS == 32:
                                new_den_upper, new_past_upper = zero, zero
                            if step < pairs:
                                if slot == 0:
                                    cv.sync_block_wait("cube", "vector", 4, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                else:
                                    cv.sync_block_wait("cube", "vector", 5, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                logical_pair = first_pair + step
                                page0, mapped0 = _page(table, logical_pair * 2, TABLE_PAGES, PHYSICAL_PAGES)
                                page1, mapped1 = _page(table, logical_pair * 2 + 1, TABLE_PAGES, PHYSICAL_PAGES)
                                ks0 = k_scale + (page0 * KV_HEADS + kv_head) * 128
                                ks1 = k_scale + (page1 * KV_HEADS + kv_head) * 128
                                src = qk_base + slot * 32768
                                dst = p_base + slot * 32768
                                anchor, new_den, new_past = _pair_weights(
                                    src, dst, qs, ks0, ks1, rows, col, anchor, mapped0, mapped1, q0, count, base, logical_pair,
                                    PREFIX,
                                )
                                if VECTOR_ROWS == 32:
                                    anchor_upper, new_den_upper, new_past_upper = _pair_weights(
                                        src, dst, qs_upper, ks0, ks1, upper, col, anchor_upper,
                                        mapped0, mapped1, q0, count, base, logical_pair, PREFIX,
                                    )
                                if slot == 0:
                                    cv.sync_block_set("vector", "cube", 8, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                                else:
                                    cv.sync_block_set("vector", "cube", 11, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                            if step >= 2:
                                # The QK-ready event follows the FIX write of PV from two steps earlier.
                                if step >= pairs:
                                    if slot == 0:
                                        cv.sync_block_wait("cube", "vector", 9, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                    else:
                                        cv.sync_block_wait("cube", "vector", 10, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                                product = pv_base + ((step - 2) & 3) * 16384
                                accum, den = _merge_pair(product, rows, col, accum, den,
                                                         tl.where(slot == 0, past_even, past_odd),
                                                         tl.where(slot == 0, den_even, den_odd))
                                if VECTOR_ROWS == 32:
                                    accum_upper, den_upper = _merge_pair(
                                        product, upper, col, accum_upper, den_upper,
                                        tl.where(slot == 0, past_even_upper, past_odd_upper),
                                        tl.where(slot == 0, den_even_upper, den_odd_upper),
                                    )
                            if slot == 0:
                                past_even, den_even = new_past, new_den
                                if VECTOR_ROWS == 32:
                                    past_even_upper, den_even_upper = new_past_upper, new_den_upper
                            else:
                                past_odd, den_odd = new_past, new_den
                                if VECTOR_ROWS == 32:
                                    past_odd_upper, den_odd_upper = new_past_upper, new_den_upper
                        if PREFIX:
                            tl.store(anchor_out + task * 128 + rows, anchor)
                        value_scale = tl.load(value_head_scales + kv_head)
                        inv = 1.0 / tl.where(den > 0.0, den, 1.0)
                        inv *= value_scale
                        dst = _query_address(rows, unused_first, q0, group, HEADS)
                        tl.store(output + dst[:, None] * 128 + col[None, :], accum * inv[:, None],
                                 (q0 + rows // 2 < count)[:, None])
                        if VECTOR_ROWS == 32:
                            if PREFIX:
                                tl.store(anchor_out + task * 128 + upper, anchor_upper)
                            value_scale = tl.load(value_head_scales + kv_head)
                            inv = 1.0 / tl.where(den_upper > 0.0, den_upper, 1.0)
                            inv *= value_scale
                            dst = _query_address(upper, unused_first, q0, group, HEADS)
                            tl.store(output + dst[:, None] * 128 + col[None, :], accum_upper * inv[:, None],
                                     (q0 + upper // 2 < count)[:, None])


@triton.jit
def _epilogue_subblock_accepted(raw_flags, start):
    all_lower = (tl.load(raw_flags + start) == -1) & (tl.load(raw_flags + start + 1) == -1)
    all_upper = (tl.load(raw_flags + start + 8) == -1) & (tl.load(raw_flags + start + 9) == -1)
    return all_lower & all_upper


@triton.jit
def prepare_epilogue_fallback_tiles(
    raw_flags, prefix_flags, query_codes, query_scales, offsets, fallback_query, fallback_scales,
    TILES: tl.constexpr, MAX_QUERY: tl.constexpr, TOKENS: tl.constexpr, HEADS: tl.constexpr,
):
    tile, group = tl.program_id(0), tl.program_id(1)
    task = group * TILES + tile
    left = _epilogue_subblock_accepted(raw_flags, 32 * task)
    right = _epilogue_subblock_accepted(raw_flags, 32 * task + 16)
    halves = tl.arange(0, 2)
    flags = tl.where(halves == 0, left, right).to(tl.int32)
    tl.store(prefix_flags + 2 * task + halves, flags)
    if ~left | ~right:
        first, count, q0 = _query_tile(offsets, tile, group // (HEADS // 2), MAX_QUERY, TOKENS)
        if q0 < count:
            cols = tl.arange(0, 128)
            for half in range(2):
                rows = half * 64 + tl.arange(0, 64)
                source = _query_address(rows, first, q0, group, HEADS)
                live = q0 + rows // 2 < count
                codes = tl.load(query_codes + source[:, None] * 128 + cols[None, :],
                                live[:, None], other=0)
                dst = (task * 128 + rows[:, None]) * 128 + cols[None, :]
                tl.store(fallback_query + dst, codes)
                scales = tl.load(query_scales + source, live, other=0.0)
                tl.store(fallback_scales + task * 128 + rows, scales)


def npu_paired_paged_prefill(q, k, v, table, lengths, offsets, queries, keys, output, *,
                            value_head_scales, workspace_tiles, carry_pv=False, grouped_fallback=False, fused_kv=False, normalize_tokens=0, packed_page_indices=False):
    assert carry_pv and queries == 8192 and keys == 32768
    assert grouped_fallback and fused_kv and normalize_tokens == 32 and packed_page_indices
    assert workspace_tiles == 128 and output.is_contiguous() and output.dtype in (torch.float16, torch.bfloat16)
    assert lengths.shape == (1,) and offsets.shape == (2,)
    assert q.codes.shape == (8192, 16, 128) and table.shape == (1, 256)
    heads = q.codes.shape[1]
    pages, _, kv_heads, _ = k.codes.shape
    tokens = q.codes.shape[0]
    tiles = triton.cdiv(queries, 64)
    batch, logical_pages = table.shape
    groups = batch * (heads // 2)
    tasks = tiles * groups
    max_pairs = triton.cdiv(logical_pages, 2)
    workspace_tiles = min(workspace_tiles, tiles)
    device = q.codes.device
    prefix_table = table
    if fused_kv:
        prepared = kv_buffers(k, table)
        if packed_page_indices:
            assert pages == 256 and batch == 1
            prefix_table = torch.empty((136,), dtype=torch.int32, device=device)
            prepare_kv_with_plan(k, v, table, prepared, 128, prefix_table, value_head_scales)
        else:
            prepare_kv(k, v, table, prepared, 128)
        key, ks, words, value, prepared_value = prepared
        carried_scale = words.view(torch.float32)
    else:
        key = k.codes.transpose(1, 2).contiguous()
        ks = k.scales.transpose(1, 2).contiguous()
        indices = torch.where((table >= 0) & (table < pages), table, 0)
        if logical_pages % 2:
            indices = torch.cat((indices, table.new_zeros((batch, 1))), dim=1)
        codes = v.codes.index_select(0, indices.reshape(-1)).view(batch, max_pairs, 2, 128, kv_heads, 128)
        codes = codes.permute(0, 4, 1, 2, 3, 5).contiguous().view(batch, kv_heads, max_pairs, 256, 128)
        value = codes.half()
        carried_scale = ks
    query = torch.empty((tasks, 128, 128), dtype=torch.int8, device=device)
    qs = torch.empty((tasks, 128), dtype=torch.float32, device=device)
    workspace_tasks = workspace_tiles * groups
    scores = torch.empty((workspace_tasks, 2, 2, 128, 128), dtype=torch.int32, device=device)
    probabilities = torch.empty((workspace_tasks, 2, 128, 256), dtype=torch.float16, device=device)
    products = torch.empty((workspace_tasks, 4, 128, 128), dtype=torch.float32, device=device)
    state_tasks = tasks
    numerator = torch.empty((state_tasks, 128, 128), dtype=torch.float32, device=device)
    denominator = torch.empty((state_tasks, 128), dtype=torch.float32, device=device)
    anchor = torch.empty_like(denominator)
    prefix_flags = None
    prefix_num, prefix_den, prefix_anchor = numerator, denominator, anchor
    if carry_pv:
        from .attention_ascend_carried import (
            FIXED_ANCHOR_MAX_MASS, FIXED_ANCHOR_MIN_MASS, FIXED_ANCHOR_PROBABILITY_BITS,
            FIXED_ANCHOR_V_SCALE_LIMIT, check_prefix_mass, token_prefill_carried,
        )

        prefix_flags = torch.empty((tasks, 2), dtype=torch.int32, device=device)
        raw_flags = torch.empty((tasks, 2, 16), dtype=torch.int32, device=device)
        carry_value = prepared_value if fused_kv else codes.bfloat16()
        carry_probabilities = probabilities.view(torch.bfloat16)
    if grouped_fallback:
        assert workspace_tiles == tiles and batch == 1
        workers = 24
        span = triton.cdiv(tasks, workers)
        enabled = torch.empty((workers,), dtype=torch.int32, device=device)
    assert q.codes.is_contiguous() and q.scales.is_contiguous()
    for first_tile in range(0, tiles, workspace_tiles):
        grid = (min(workspace_tiles, tiles - first_tile), groups, 1)
        if carry_pv:
            token_prefill_carried[grid](
                q.codes, key, carry_value, q.scales, carried_scale, prefix_table, lengths, offsets,
                scores, carry_probabilities, output.view(torch.float32),
                raw_flags.view(torch.float32), numerator, first_tile,
                tiles, workspace_tiles, queries, keys, tokens, heads, kv_heads, pages, table.stride(0),
                logical_pages, max_pairs, 128 ** -0.5, FIXED_ANCHOR_PROBABILITY_BITS,
                num_warps=4, num_stages=1, multibuffer=False, disable_auto_inject_block_sync=True,
            )
            prepare_epilogue_fallback_tiles[grid](
                raw_flags, prefix_flags, q.codes, q.scales, offsets, query, qs, tiles, queries, tokens, heads,
                num_warps=4, multibuffer=False,
            )
        if grouped_fallback:
            mark_fallback_groups[(workers,)](prefix_flags, enabled, tasks, span, triton.next_power_of_2(span),
                                            num_warps=4, multibuffer=False)
            tail_kernel = token_prefill_grouped_output if normalize_tokens > 0 else token_prefill_grouped
            output_args = (output, value_head_scales) if normalize_tokens > 0 else ()
            tail_kernel[(workers,)](
                enabled, *output_args, query, key, value, qs, ks, table, lengths, offsets,
                scores, probabilities, products, anchor, denominator, numerator, prefix_flags, first_tile,
                tiles, workspace_tiles, queries, keys, tokens, heads, kv_heads, pages, table.stride(0),
                logical_pages, max_pairs, 128 ** -0.5, 32, False, tasks, JOINED=True, SPAN=span,
                num_warps=4, num_stages=1, multibuffer=False, disable_auto_inject_block_sync=True,
            )
        else:
            for prefix in ((False,) if carry_pv else (True, False)):
                token_prefill_pairs[grid](
                    query, key, value, qs, ks, table, lengths, offsets,
                    scores, probabilities, products, prefix_anchor if prefix else anchor,
                    prefix_den if prefix else denominator, prefix_num if prefix else numerator, prefix_flags, first_tile,
                    tiles, workspace_tiles, queries, keys, tokens, heads, kv_heads, pages, table.stride(0), logical_pages, max_pairs,
                    128 ** -0.5, 64 if prefix else 32, prefix, tasks,
                    JOINED=carry_pv, num_warps=4, num_stages=1, multibuffer=False, disable_auto_inject_block_sync=True,
                )
    if normalize_tokens <= 0:
        finish_contiguous[(tiles, batch, 16)](
            numerator, denominator, offsets, output, tiles, queries, tokens, heads, 4, value_head_scales, kv_heads, 1.0,
            num_warps=4, multibuffer=False,
        )
    return output
