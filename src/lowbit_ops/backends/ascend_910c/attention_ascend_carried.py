"""Ascend paired prefill with a fixed BF16 prefix anchor and one Cube PV write."""

import math

import triton
import triton.language as tl
from triton.experimental.tle import language as tle
from triton.language.extra.cann import extension as cv

from lowbit_ops.backends.ascend_910c.attention_ascend import _query_tile
from lowbit_ops.backends.ascend_910c.attention_ascend_pairs import _page

FIXED_ANCHOR_MIN_MASS = math.exp(-40.0)
FIXED_ANCHOR_MAX_MASS = math.exp(40.0)
# BF16 encoding of 2**90. 32768 * 128 * 2**90 is finite in FP32.
FIXED_ANCHOR_PROBABILITY_BITS = (127 + 90) << 7
FIXED_ANCHOR_V_SCALE_LIMIT = 2.0 ** 64


@triton.jit
def _publish_scores(q, key, table, scores, pair, kv_head, square,
                    KV_HEADS: tl.constexpr, TABLE_PAGES: tl.constexpr, PHYSICAL: tl.constexpr):
    page0, _ = _page(table, pair * 2, TABLE_PAGES, PHYSICAL)
    page1, _ = _page(table, pair * 2 + 1, TABLE_PAGES, PHYSICAL)
    score = scores + (pair & 1) * 32768
    k0 = tle.load(key + (page0.to(tl.int64) * KV_HEADS + kv_head) * 16384 + square, is_async=False)
    tl.store(score + square, tl.dot(q, tl.trans(k0), out_dtype=tl.int32))
    k1 = tle.load(key + (page1.to(tl.int64) * KV_HEADS + kv_head) * 16384 + square, is_async=False)
    tl.store(score + square + 16384, tl.dot(q, tl.trans(k1), out_dtype=tl.int32))
    if (pair & 1) == 0:
        cv.sync_block_set("cube", "vector", 4, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
    else:
        cv.sync_block_set("cube", "vector", 5, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)


@triton.jit
def _load_pv(value, probabilities, pair, cols, wide):
    v = tle.load(value + pair * 32768 + wide[:, None] * 128 + cols[None, :], is_async=False)
    if (pair & 1) == 0:
        cv.sync_block_wait("vector", "cube", 8, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
    else:
        cv.sync_block_wait("vector", "cube", 11, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
    p = tle.load(probabilities + (pair & 1) * 32768 + cols[:, None] * 256 + wide[None, :], is_async=False)
    return p, v


@triton.jit
def _page_weights(scores, probabilities, qs, ks, mapped, rows, cols, PROBABILITY_BITS: tl.constexpr):
    if mapped:
        packed = tle.load(scores + rows[:, None] * 128 + cols[None, :], is_async=False).to(tl.float32)
        logits = packed * (qs[:, None] * tl.load(ks + cols)[None, :])
        weight = tl.exp(logits)
    else:
        weight = tl.zeros((64, 128), tl.float32)
    bits = weight.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    bounded = tl.minimum(bits, tl.full((), PROBABILITY_BITS, tl.uint16)).to(tl.bfloat16, bitcast=True)
    tl.store(probabilities + rows[:, None] * 256 + cols[None, :], bounded)
    return tl.sum(weight, axis=1)


@triton.jit(do_not_specialize=["first_tile"])
def token_prefill_carried(
    query, key, value, q_scale, k_scale, table, lengths, offsets,
    scores, probabilities, anchor_out, den_out, num_out, first_tile,
    TILES: tl.constexpr, WORKSPACE_TILES: tl.constexpr, MAX_QUERY: tl.constexpr, MAX_KEYS: tl.constexpr,
    TOKENS: tl.constexpr, HEADS: tl.constexpr, KV_HEADS: tl.constexpr, PHYSICAL: tl.constexpr,
    TABLE_STRIDE: tl.constexpr, TABLE_PAGES: tl.constexpr, MAX_PAIRS: tl.constexpr,
    SCALE: tl.constexpr, PROBABILITY_BITS: tl.constexpr,
):
    local_tile, group = tl.program_id(0), tl.program_id(1)
    block = first_tile + local_tile
    groups: tl.constexpr = HEADS // 2
    batch = group // groups
    kv_head = (group % groups) * 2 // (HEADS // KV_HEADS)
    task = (group * TILES + block).to(tl.int64)
    slot_task = (group * WORKSPACE_TILES + local_tile).to(tl.int64)
    _, count, q0 = _query_tile(offsets, block, batch, MAX_QUERY, TOKENS)
    length = tl.minimum(tl.maximum(tl.load(lengths + batch), 0), MAX_KEYS)
    base = length - count
    full = tl.where((q0 + 64 <= count) & (base >= 0), (base + q0 + 1) // 256, 0)
    pages = table + batch * TABLE_STRIDE
    qk = scores + slot_task * 65536
    prob = probabilities + slot_task * 65536
    value += (batch * KV_HEADS + kv_head) * MAX_PAIRS * 32768
    cols = tl.arange(0, 128)

    with cv.scope(core_mode="cube"):
        if full > 0:
            square = cols[:, None] * 128 + cols[None, :]
            wide = tl.arange(0, 256)
            q = tle.load(query + task * 16384 + square, is_async=False)
            _publish_scores(q, key, pages, qk, 0, kv_head, square, KV_HEADS, TABLE_PAGES, PHYSICAL)
            if full > 1:
                _publish_scores(q, key, pages, qk, 1, kv_head, square, KV_HEADS, TABLE_PAGES, PHYSICAL)
            p, v = _load_pv(value, prob, 0, cols, wide)
            partial = tl.dot(p, v, out_dtype=tl.float32)
            for pair in range(1, full):
                if pair + 1 < full:
                    _publish_scores(q, key, pages, qk, pair + 1, kv_head, square, KV_HEADS, TABLE_PAGES, PHYSICAL)
                p, v = _load_pv(value, prob, pair, cols, wide)
                partial = tl.dot(p, v, partial, out_dtype=tl.float32)
            tl.store(num_out + task * 16384 + square, partial)

    with cv.scope(core_mode="vector"):
        sub = cv.sub_vec_id().to(tl.int32)
        rows = sub * 64 + tl.arange(0, 64)
        qs = tl.load(q_scale + task * 128 + rows) * SCALE
        den = tl.zeros((64,), tl.float32)
        for pair in range(full):
            slot = pair & 1
            if slot == 0:
                cv.sync_block_wait("cube", "vector", 4, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
            else:
                cv.sync_block_wait("cube", "vector", 5, cv.PIPE.PIPE_FIX, cv.PIPE.PIPE_MTE2)
            page0, mapped0 = _page(pages, pair * 2, TABLE_PAGES, PHYSICAL)
            page1, mapped1 = _page(pages, pair * 2 + 1, TABLE_PAGES, PHYSICAL)
            ks0 = k_scale + (page0 * KV_HEADS + kv_head) * 128
            ks1 = k_scale + (page1 * KV_HEADS + kv_head) * 128
            score = qk + slot * 32768
            dst = prob + slot * 32768
            den0 = _page_weights(score, dst, qs, ks0, mapped0, rows, cols, PROBABILITY_BITS)
            den1 = _page_weights(score + 16384, dst + 128, qs, ks1, mapped1, rows, cols, PROBABILITY_BITS)
            den += den0 + den1
            if slot == 0:
                cv.sync_block_set("vector", "cube", 8, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
            else:
                cv.sync_block_set("vector", "cube", 11, cv.PIPE.PIPE_MTE3, cv.PIPE.PIPE_MTE2)
        tl.store(anchor_out + task * 128 + rows, tl.where(den > 0.0, 0.0, -float("inf")))
        tl.store(den_out + task * 128 + rows, den)


@triton.jit(do_not_specialize=["first_tile"])
def check_prefix_mass(
    den_out, prefix_flags, value_head_scales, table, lengths, offsets, first_tile,
    TILES: tl.constexpr, WORKSPACE_TILES: tl.constexpr, MAX_QUERY: tl.constexpr, MAX_KEYS: tl.constexpr,
    TOKENS: tl.constexpr, HEADS: tl.constexpr, KV_HEADS: tl.constexpr, PHYSICAL: tl.constexpr,
    TABLE_STRIDE: tl.constexpr, TABLE_PAGES: tl.constexpr, TABLE_WIDTH: tl.constexpr,
    MASS_MIN: tl.constexpr, MASS_MAX: tl.constexpr, V_SCALE_LIMIT: tl.constexpr,
):
    block, group = first_tile + tl.program_id(0), tl.program_id(1)
    groups: tl.constexpr = HEADS // 2
    batch = group // groups
    kv_head = (group % groups) * 2 // (HEADS // KV_HEADS)
    task = (group * TILES + block).to(tl.int64)
    _, count, q0 = _query_tile(offsets, block, batch, MAX_QUERY, TOKENS)
    length = tl.minimum(tl.maximum(tl.load(lengths + batch), 0), MAX_KEYS)
    base = length - count
    full = tl.where((q0 + 64 <= count) & (base >= 0), (base + q0 + 1) // 256, 0)
    index = tl.arange(0, TABLE_WIDTH)
    page = tl.load(table + batch * TABLE_STRIDE + index, (index < TABLE_PAGES) & (index < 2 * full), other=-1)
    has_key = tl.sum(((page >= 0) & (page < PHYSICAL)).to(tl.int32), axis=0) != 0
    value_scale = tl.load(value_head_scales + kv_head)
    usable_scale = (value_scale > 0.0) & (value_scale <= V_SCALE_LIMIT)
    den = tl.load(den_out + task * 128 + tl.arange(0, 128)).reshape((2, 64))
    # The uncapped FP32 mass rejects every row whose BF16 probability was capped.
    usable_mass = ((den >= MASS_MIN) & (den <= MASS_MAX)) | ~has_key
    accepted = tl.min(usable_mass.to(tl.int32), axis=1) != 0
    tl.store(prefix_flags + 2 * task + tl.arange(0, 2), (usable_scale & accepted).to(tl.int32))
