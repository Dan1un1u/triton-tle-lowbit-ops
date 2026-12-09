"""Explicit Ascend Cube/Vector pipeline for INT8 paged prefill."""

import math

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle
from triton.language.extra.cann import extension as cv

from lowbit_ops.quantization.kernel_utils import exp_weight


@triton.jit
def _query_tile(query_offsets, block, batch, MAX_QUERY: tl.constexpr, TOKENS: tl.constexpr):
    first = tl.load(query_offsets + batch)
    last = tl.load(query_offsets + batch + 1)
    count = last - first
    valid = (first >= 0) & (last <= TOKENS) & (count > 0) & (count <= MAX_QUERY)
    return tl.where(valid, first, 0), tl.where(valid, count, 0), block * 64


@triton.jit
def _query_address(rows, first, first_in_tile, group, HEADS: tl.constexpr):
    return (first + first_in_tile + rows // 2) * HEADS + (group % (HEADS // 2)) * 2 + rows % 2


@triton.jit
def pack_query(query, scales, offsets, packed, packed_scales,
               TILES: tl.constexpr, MAX_QUERY: tl.constexpr, TOKENS: tl.constexpr, HEADS: tl.constexpr):
    block, group, half = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    first, count, q0 = _query_tile(offsets, block, group // (HEADS // 2), MAX_QUERY, TOKENS)
    rows = half * 64 + tl.arange(0, 64)
    cols = tl.arange(0, 128)
    src = _query_address(rows, first, q0, group, HEADS)
    valid = q0 + rows // 2 < count
    dst = (group * TILES + block) * 128 + rows
    codes = tl.load(query + src[:, None] * 128 + cols[None, :], valid[:, None], other=0)
    tl.store(packed + dst[:, None] * 128 + cols[None, :], codes)
    tl.store(packed_scales + dst, tl.load(scales + src, valid, other=0.0))


@triton.jit
def sum_value_page(values, out):
    page_and_head = tl.program_id(0)
    lane = tl.arange(0, 128)
    offset = page_and_head * 16384 + lane[:, None] * 128 + lane[None, :]
    tile = tle.load(values + offset, is_async=False)
    tl.store(out + page_and_head * 128 + lane, tl.sum(tile.to(tl.int32), axis=0))


@triton.jit
def _physical_page(table, step, PHYSICAL_PAGES: tl.constexpr):
    page = tl.load(table + step)
    mapped = (page >= 0) & (page < PHYSICAL_PAGES)
    return tl.where(mapped, page, 0).to(tl.int32), mapped


@triton.jit
def _page_logits(score, qs, ks, r, k, mapped, q0, count, base, step, needs_mask,
                 LOG2: tl.constexpr):
    offsets = r[:, None] * 128 + k[None, :]
    qk = tle.load(score + offsets, is_async=False).to(tl.float32)
    product_scale = qs[:, None] * tl.load(ks + k)[None, :]
    logits = qk * product_scale
    if LOG2:
        logits = tl.floor(logits + 0.5)
    if needs_mask:
        tokens = q0 + r // 2
        key = step * 128 + k
        last_visible = tl.where(mapped & (tokens < count), base + tokens, -1)
        logits = tl.where(key[None, :] <= last_visible[:, None], logits, -float("inf"))
    return logits, offsets


@triton.jit
def _page_needs_mask(mapped, q0, count, base, step, SKIP_FULL_PREFIX: tl.constexpr):
    if SKIP_FULL_PREFIX:
        return (mapped == 0) | (q0 + 64 > count) | (step * 128 + 127 > base + q0)
    return True


@triton.jit
def _probability(score, output, qs, ks, vs, r, k, mapped, q0, count, base, step,
                 SKIP_FULL_PREFIX: tl.constexpr, HEADWISE: tl.constexpr,
                 PV_INT8: tl.constexpr, LOG2: tl.constexpr, previous_max=None, RUNNING_MAX: tl.constexpr = False):
    needs_mask = _page_needs_mask(mapped, q0, count, base, step, SKIP_FULL_PREFIX)
    logits, offsets = _page_logits(score, qs, ks, r, k, mapped, q0, count, base, step, needs_mask, LOG2)
    maximum = tl.max(logits, axis=1)
    if RUNNING_MAX:
        maximum = tl.maximum(previous_max, maximum)
    anchor = tl.where(maximum == -float("inf"), 0.0, maximum)
    if LOG2:
        # Share one integer distance tile between the denominator and the packed P.
        # Exponent zero encodes zero when the distance reaches 127 or the entry is masked.
        distance = tl.minimum(anchor[:, None] - logits, 127.0).to(tl.int32)
        weights = ((127 - distance) << 23).to(tl.float32, bitcast=True)
    else:
        weights = tl.exp2(logits - anchor[:, None])
    denominator = tl.sum(weights, axis=1)
    if HEADWISE:
        if not PV_INT8:
            tl.store(output + offsets, weights.to(tl.float16))
        elif LOG2:
            # floor(127 * 2**(-d) + 0.5) is zero once d reaches eight.
            code = tl.minimum(128 >> tl.minimum(distance, 8), 127)
            tl.store(output + offsets, code.to(tl.int8))
        else:
            code = tl.minimum(tl.floor(weights * 127.0 + 0.5), 127.0)
            tl.store(output + offsets, code.to(tl.int8))
        if RUNNING_MAX:
            scale = tl.exp2(previous_max - anchor)
        else:
            scale = tl.full((r.shape[0],), 1.0, tl.float32)
    else:
        weighted = weights * tl.load(vs + k)[None, :]
        scale = tl.max(weighted, axis=1) * (1.0 / 255.0)
        inverse = 1.0 / tl.maximum(scale, 1.0e-30)
        code = tl.minimum(tl.floor(weighted * inverse[:, None] + 0.5), 255.0)
        tl.store(output + offsets, (code - 128.0).to(tl.int8))
    return maximum, denominator, scale


@triton.jit
def _probability_words(score, output, qs, ks, rows, mapped, q0, count, base, step,
                       SKIP_FULL_PREFIX: tl.constexpr):
    columns = tl.arange(0, 64)
    needs_mask = _page_needs_mask(mapped, q0, count, base, step, SKIP_FULL_PREFIX)
    lower, _ = _page_logits(score, qs, ks, rows, columns, mapped, q0, count, base, step, needs_mask, False)
    upper, _ = _page_logits(score, qs, ks, rows, columns + 64, mapped, q0, count, base, step, needs_mask, False)
    maximum = tl.maximum(tl.max(lower, axis=1), tl.max(upper, axis=1))
    anchor = tl.where(maximum == -float("inf"), 0.0, maximum)
    lower_weight = tl.exp2(lower - anchor[:, None])
    upper_weight = tl.exp2(upper - anchor[:, None])
    denominator = tl.sum(lower_weight + upper_weight, axis=1)
    lower_code = tl.minimum(tl.floor(lower_weight * 127.0 + 0.5), 127.0)
    upper_code = tl.minimum(tl.floor(upper_weight * 127.0 + 0.5), 127.0)
    # One word stores the P codes of keys k and k+64. The Cube loads it as two bytes.
    packed = (lower_code + upper_code * 256.0).to(tl.int16)
    tl.store(output + rows[:, None] * 64 + columns[None, :], packed)
    return maximum, denominator, tl.full((rows.shape[0],), 1.0, tl.float32)


@triton.jit
def _consume(product, v_sum, rows, cols, m, d, p, history_max, history_den, history_values,
             HEADWISE: tl.constexpr, LOG2: tl.constexpr, RUNNING_MAX: tl.constexpr = False):
    offsets = rows[:, None] * 128 + cols[None, :]
    raw = tle.load(product + offsets, is_async=False)
    if HEADWISE:
        values = raw.to(tl.float32)
    else:
        correction = tl.load(v_sum + cols) * 128
        values = (raw + correction[None, :]).to(tl.float32)
    if RUNNING_MAX:
        # The probabilities already use m. Only the previous state needs rebasing.
        numerator = tl.fma(history_values, p[:, None], values)
        denominator = tl.fma(history_den, p, d)
        maximum = m
    else:
        maximum = tl.maximum(history_max, m)
        safe = tl.where(maximum == -float("inf"), 0.0, maximum)
        past_weight = exp_weight(history_max - safe, LOG2)
        page_weight = exp_weight(m - safe, LOG2)
        numerator = history_values * past_weight[:, None] + values * (p * page_weight)[:, None]
        denominator = history_den * past_weight + d * page_weight
    return maximum, denominator, numerator


@triton.jit(do_not_specialize=["first_tile"])
def token_prefill(
    query, key, value, query_scale, key_scale, value_scale, value_sum, table, lengths, offsets,
    scores, probabilities, products, den_out, num_out, first_tile,
    TILES: tl.constexpr, WORKSPACE_TILES: tl.constexpr, MAX_QUERY: tl.constexpr, MAX_KEYS: tl.constexpr, TOKENS: tl.constexpr,
    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, PHYSICAL_PAGES: tl.constexpr,
    TABLE_STRIDE: tl.constexpr, QK_SCALE: tl.constexpr, SKIP_FULL_PREFIX: tl.constexpr,
    HEADWISE: tl.constexpr = False, PV_INT8: tl.constexpr = True, LOG2: tl.constexpr = False,
    SPLIT_VECTOR_ROWS: tl.constexpr = False, probability_words=None, RUNNING_MAX: tl.constexpr = False,
):
    slot_tile, group = tl.program_id(0), tl.program_id(1)
    block = slot_tile + first_tile
    groups: tl.constexpr = HEADS // 2
    batch = group // groups
    kv_head = ((group % groups) * 2) // (HEADS // KV_HEADS)
    task = (group * TILES + block).to(tl.int64)
    workspace_task = (group * WORKSPACE_TILES + slot_tile).to(tl.int64)
    start_token, count, q0 = _query_tile(offsets, block, batch, MAX_QUERY, TOKENS)
    seq_len = tl.minimum(tl.maximum(tl.load(lengths + batch), 0), MAX_KEYS)
    base = seq_len - count
    active = (q0 < count) & (base >= 0)
    pages = tl.where(active, tl.cdiv(tl.minimum(seq_len, base + q0 + 64), 128), 0)
    table += batch * TABLE_STRIDE
    columns = tl.arange(0, 128)
    qk_base = scores + workspace_task * (2 * 16384)
    p_base = probabilities + workspace_task * (2 * 16384)
    pv_base = products + workspace_task * (4 * 16384)
    if probability_words is not None:
        p_words_base = probability_words + workspace_task * (2 * 8192)

    with cv.scope(core_mode="cube"):
        matrix = columns[:, None] * 128 + columns[None, :]
        q = tle.load(query + task * 16384 + matrix, is_async=False)
        for step in range(pages + 1):
            if step < pages:
                page, unused_mapping = _physical_page(table, step, PHYSICAL_PAGES)
                k = tle.load(key + (page.to(tl.int64) * KV_HEADS + kv_head) * 16384 + matrix, is_async=False)
                qk = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
                slot = step & 1
                tl.store(qk_base + slot * 16384 + matrix, qk)
                if slot == 0:
                    cv.sync_block_set("cube", "vector", 4, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                else:
                    cv.sync_block_set("cube", "vector", 5, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
            if step > 0:
                prior = step - 1
                slot = prior & 1
                page, unused_mapping = _physical_page(table, prior, PHYSICAL_PAGES)
                v = tle.load(value + (page.to(tl.int64) * KV_HEADS + kv_head) * 16384 + matrix, is_async=False)
                if slot == 0:
                    cv.sync_block_wait("vector", "cube", 8, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                else:
                    cv.sync_block_wait("vector", "cube", 11, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                p = tle.load(p_base + slot * 16384 + matrix, is_async=False)
                if PV_INT8:
                    pv = tl.dot(p, v, out_dtype=tl.int32)
                else:
                    pv = tl.dot(p, v, out_dtype=tl.float32)
                tl.store(pv_base + (prior & 3) * 16384 + matrix, pv)
                if step >= pages - 1:
                    if slot == 0:
                        cv.sync_block_set("cube", "vector", 9, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                    else:
                        cv.sync_block_set("cube", "vector", 10, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)

    with cv.scope(core_mode="vector"):
        row_count: tl.constexpr = 32 if SPLIT_VECTOR_ROWS else 64
        rows = cv.sub_vec_id().to(tl.int32) * 64 + tl.arange(0, row_count)
        qs = tl.load(query_scale + task * 128 + rows) * QK_SCALE
        history_max = tl.full((row_count,), -float("inf"), tl.float32)
        probability_max = history_max
        history_den = tl.zeros((row_count,), tl.float32)
        history_values = tl.zeros((row_count, 128), tl.float32)
        max_even = tl.full((row_count,), -float("inf"), tl.float32)
        max_odd = tl.full((row_count,), -float("inf"), tl.float32)
        den_even = tl.zeros((row_count,), tl.float32)
        den_odd = tl.zeros((row_count,), tl.float32)
        scale_even = tl.zeros((row_count,), tl.float32)
        scale_odd = tl.zeros((row_count,), tl.float32)
        if SPLIT_VECTOR_ROWS:
            upper = rows + row_count
            qs_upper = tl.load(query_scale + task * 128 + upper) * QK_SCALE
            history_max_upper = history_max
            history_den_upper = history_den
            history_values_upper = history_values
            max_even_upper, max_odd_upper = max_even, max_odd
            den_even_upper, den_odd_upper = den_even, den_odd
            scale_even_upper, scale_odd_upper = scale_even, scale_odd

        for step in range(pages + 2):
            new_max = tl.full((row_count,), -float("inf"), tl.float32)
            new_den = tl.zeros((row_count,), tl.float32)
            new_scale = tl.zeros((row_count,), tl.float32)
            if SPLIT_VECTOR_ROWS:
                new_max_upper, new_den_upper, new_scale_upper = new_max, new_den, new_scale
            slot = step & 1
            if step < pages:
                if slot == 0:
                    cv.sync_block_wait("cube", "vector", 4, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                else:
                    cv.sync_block_wait("cube", "vector", 5, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                page, mapped = _physical_page(table, step, PHYSICAL_PAGES)
                head_offset = (page * KV_HEADS + kv_head) * 128
                if probability_words is not None:
                    new_max, new_den, new_scale = _probability_words(
                        qk_base + slot * 16384, p_words_base + slot * 8192, qs, key_scale + head_offset,
                        rows, mapped, q0, count, base, step, SKIP_FULL_PREFIX,
                    )
                else:
                    new_max, new_den, new_scale = _probability(
                        qk_base + slot * 16384, p_base + slot * 16384, qs,
                        key_scale + head_offset, value_scale + head_offset,
                        rows, columns, mapped, q0, count, base, step, SKIP_FULL_PREFIX, HEADWISE, PV_INT8, LOG2,
                        probability_max, RUNNING_MAX,
                    )
                if RUNNING_MAX:
                    probability_max = new_max
                if SPLIT_VECTOR_ROWS:
                    new_max_upper, new_den_upper, new_scale_upper = _probability(
                        qk_base + slot * 16384, p_base + slot * 16384, qs_upper,
                        key_scale + head_offset, value_scale + head_offset,
                        upper, columns, mapped, q0, count, base, step, SKIP_FULL_PREFIX, HEADWISE, PV_INT8, LOG2,
                    )
                if slot == 0:
                    cv.sync_block_set("vector", "cube", 8, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
                else:
                    cv.sync_block_set("vector", "cube", 11, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
            if step >= 2:
                # QK readiness also follows the PV store from two iterations earlier.
                if step >= pages:
                    if slot == 0:
                        cv.sync_block_wait("cube", "vector", 9, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                    else:
                        cv.sync_block_wait("cube", "vector", 10, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
                prior = step - 2
                if HEADWISE:
                    v_offset = 0
                else:
                    page, unused_mapping = _physical_page(table, prior, PHYSICAL_PAGES)
                    v_offset = (page * KV_HEADS + kv_head) * 128
                previous_max = tl.where(slot == 0, max_even, max_odd)
                previous_den = tl.where(slot == 0, den_even, den_odd)
                previous_scale = tl.where(slot == 0, scale_even, scale_odd)
                history_max, history_den, history_values = _consume(
                    pv_base + (prior & 3) * 16384, value_sum + v_offset, rows, columns,
                    previous_max, previous_den, previous_scale, history_max, history_den,
                    history_values, HEADWISE, LOG2, RUNNING_MAX,
                )
                if SPLIT_VECTOR_ROWS:
                    history_max_upper, history_den_upper, history_values_upper = _consume(
                        pv_base + (prior & 3) * 16384, value_sum + v_offset, upper, columns,
                        tl.where(slot == 0, max_even_upper, max_odd_upper),
                        tl.where(slot == 0, den_even_upper, den_odd_upper),
                        tl.where(slot == 0, scale_even_upper, scale_odd_upper),
                        history_max_upper, history_den_upper, history_values_upper, HEADWISE, LOG2,
                    )
            if slot == 0:
                max_even, den_even, scale_even = new_max, new_den, new_scale
                if SPLIT_VECTOR_ROWS:
                    max_even_upper, den_even_upper, scale_even_upper = new_max_upper, new_den_upper, new_scale_upper
            else:
                max_odd, den_odd, scale_odd = new_max, new_den, new_scale
                if SPLIT_VECTOR_ROWS:
                    max_odd_upper, den_odd_upper, scale_odd_upper = new_max_upper, new_den_upper, new_scale_upper
        tl.store(den_out + task * 128 + rows, history_den)
        tl.store(num_out + task * 16384 + rows[:, None] * 128 + columns[None, :], history_values)
        if SPLIT_VECTOR_ROWS:
            tl.store(den_out + task * 128 + upper, history_den_upper)
            tl.store(num_out + task * 16384 + upper[:, None] * 128 + columns[None, :], history_values_upper)


@triton.jit
def finish_contiguous(numerator, denominator, offsets, output, TILES: tl.constexpr,
                      MAX_QUERY: tl.constexpr, TOKENS: tl.constexpr, HEADS: tl.constexpr,
                      TOKEN_TILE: tl.constexpr, value_head_scales=None,
                      KV_HEADS: tl.constexpr = 0, PROBABILITY_SCALE: tl.constexpr = 1.0):
    block, batch, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    first, count, q0 = _query_tile(offsets, block, batch, MAX_QUERY, TOKENS)
    token = part * TOKEN_TILE + tl.arange(0, TOKEN_TILE)
    head = tl.arange(0, HEADS)
    dims = tl.arange(0, 128)
    task = (batch * (HEADS // 2) + head // 2) * TILES + block
    src = task[None, :] * 128 + token[:, None] * 2 + (head % 2)[None, :]
    den = tl.load(denominator + src)
    inv = 1.0 / tl.where(den > 0.0, den, 1.0)
    if value_head_scales is not None:
        # This factor is constant over all contributing pages of one KV head.
        scale = tl.load(value_head_scales + head // (HEADS // KV_HEADS)) * PROBABILITY_SCALE
        inv *= scale[None, :]
    values = tl.load(numerator + src[:, :, None] * 128 + dims[None, None, :])
    answer = tl.reshape(values * inv[:, :, None], (TOKEN_TILE, HEADS * 128))
    dst = (first + q0 + token) * (HEADS * 128)
    lanes = tl.arange(0, HEADS * 128)
    tl.store(output + dst[:, None] + lanes[None, :], answer, (q0 + token < count)[:, None])




def npu_paged_prefill(
    q, k, v, table, lengths, offsets, queries, keys, output, *, skip_full_prefix=True, workspace_tiles=32,
    value_head_scales=None, pv_int8=True, log2=False, probability_rows=None, pack_p_words=None, running_max=False,
    paired_pv=False, carry_pv=False,
):
    heads = q.codes.shape[1]
    pages, _, kv_heads, _ = k.codes.shape
    tokens = q.codes.shape[0]
    tiles = triton.cdiv(queries, 64)
    groups = table.shape[0] * (heads // 2)
    tasks = tiles * groups
    workspace_tiles = min(workspace_tiles, tiles)
    workspace_tasks = workspace_tiles * groups
    device = q.codes.device
    headwise = value_head_scales is not None
    if headwise:
        if (value_head_scales.shape != (kv_heads,) or value_head_scales.dtype != torch.float32
                or value_head_scales.device != device or not value_head_scales.is_contiguous()):
            raise ValueError("expected one contiguous on-device FP32 scale per value head")
    elif not pv_int8 or log2:
        raise ValueError("the mixed-core FP16 PV and log2 modes require fixed value head scales")
    if probability_rows is None:
        probability_rows = 32 if log2 else 64
    if probability_rows not in (32, 64):
        raise ValueError("expected 32 or 64 probability rows per Vector pass")
    if running_max and (pv_int8 or log2 or probability_rows != 64):
        raise ValueError("running-max mode requires floating Softmax and 64 Vector rows with FP16 PV")
    can_pack = headwise and pv_int8 and not log2 and probability_rows == 64
    if pack_p_words is None:
        pack_p_words = can_pack
    if pack_p_words and not can_pack:
        raise ValueError("packed P words require fixed value scales, INT8 PV and 64 Vector rows")
    if carry_pv and not paired_pv:
        raise ValueError("carry_pv requires paired prefill PV")
    if paired_pv:
        if not running_max or not headwise:
            raise ValueError("paired prefill PV requires running-max FP16 PV with fixed V head scales")
        from lowbit_ops.backends.ascend_910c.attention_ascend_pairs import npu_paired_paged_prefill

        return npu_paired_paged_prefill(
            q, k, v, table, lengths, offsets, queries, keys, output,
            value_head_scales=value_head_scales, workspace_tiles=workspace_tiles, carry_pv=carry_pv,
        )
    key = k.codes.transpose(1, 2).contiguous()
    value = v.codes.transpose(1, 2).contiguous()
    if pack_p_words:
        value = value.view(pages, kv_heads, 2, 64, 128).transpose(2, 3).contiguous().view_as(value)
    if not pv_int8:
        # INT8 codes are exactly representable in FP16. Apply the head scale at writeback.
        value = value.to(torch.float16)
    key_scale = k.scales.transpose(1, 2).contiguous()
    if headwise:
        value_scale = value_sum = value_head_scales
    else:
        value_scale = v.scales.transpose(1, 2).contiguous()
        value_sum = torch.empty((pages, kv_heads, 128), dtype=torch.int32, device=device)
        sum_value_page[(pages * kv_heads,)](value, value_sum, num_warps=4, multibuffer=False)
    query = torch.empty((tasks, 128, 128), dtype=torch.int8, device=device)
    query_scale = torch.empty((tasks, 128), dtype=torch.float32, device=device)
    scores = torch.empty((workspace_tasks, 2, 128, 128), dtype=torch.int32, device=device)
    probabilities = torch.empty_like(scores, dtype=torch.int8 if pv_int8 else torch.float16)
    probability_words = probabilities.view(torch.int16) if pack_p_words else None
    products = torch.empty((workspace_tasks, 4, 128, 128),
                           dtype=torch.int32 if pv_int8 else torch.float32, device=device)
    numerator = torch.empty_like(query, dtype=torch.float32)
    denominator = torch.empty_like(query_scale)
    pack_query[(tiles, groups, 2)](
        q.codes, q.scales, offsets, query, query_scale,
        tiles, queries, tokens, heads, num_warps=4, multibuffer=False,
    )
    # Launches in the same stream reuse the Cube/Vector handoff buffers in order.
    for first_tile in range(0, tiles, workspace_tiles):
        active_tiles = min(workspace_tiles, tiles - first_tile)
        token_prefill[(active_tiles, groups, 1)](
            query, key, value, query_scale, key_scale, value_scale, value_sum, table, lengths,
            offsets, scores, probabilities, products, denominator, numerator, first_tile,
            tiles, workspace_tiles, queries, keys,
            tokens, heads, kv_heads, pages, table.stride(0), 128 ** -0.5 * math.log2(math.e),
            skip_full_prefix, headwise, pv_int8, log2, probability_rows == 32, probability_words, running_max,
            num_warps=4, num_stages=1, multibuffer=False, disable_auto_inject_block_sync=True,
        )
    finish_contiguous[(tiles, table.shape[0], 16)](
        numerator, denominator, offsets, output, tiles, queries, tokens, heads, 4,
        value_head_scales, kv_heads, 1.0 / 127.0 if pv_int8 else 1.0,
        num_warps=4, multibuffer=False,
    )
    return output
