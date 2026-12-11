"""Fuse native INT8 QK and BF16 PV over a bounded band of KV tiles."""
from functools import lru_cache
import math

import torch
import triton
import triton.language as tl

from fringe_merge import combine_partial, merge_direct, scan_direct_mass, merge_mixed_partial, scan_mixed_mass


@triton.jit
def _band(q, k, v, qs, ks, masks, partial, peaks, masses,
          Q: tl.constexpr, K: tl.constexpr, WIN: tl.constexpr, FIRST,
          SPLITS: tl.constexpr, START: tl.constexpr, TAIL_SPLITS: tl.constexpr,
          BQ: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
          TAIL: tl.constexpr, STABLE: tl.constexpr, KEY_FIRST: tl.constexpr, NATIVE_RANGE: tl.constexpr,
          BAND_SPAN: tl.constexpr, PACK_VALUE: tl.constexpr, ANCHOR: tl.constexpr,
          MASK_AFTER_EXP: tl.constexpr, KEY_START=0, USE_KEY_START: tl.constexpr=False,
          WINDOW_STRIDE: tl.constexpr=0):
    block = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // 8
    if WINDOW_STRIDE:
        tl.static_assert(TAIL and TAIL_SPLITS == 1 and SPLITS == 1 and USE_KEY_START)
        window_index_in_class = tl.program_id(2)
        first_query = FIRST + window_index_in_class * WINDOW_STRIDE
        begin = KEY_START + window_index_in_class * WINDOW_STRIDE
        output_window = first_query // WIN
        mask_split = 0
        split = 0
    else:
        first_query = FIRST
        output_window = 0
        mask_split = tl.program_id(2)
        split = START + mask_split
        begin = KEY_START if USE_KEY_START else split * BAND_SPAN
    row = block * BQ
    q_base = q + head * Q * 128
    x = tl.load(tl.make_block_ptr(q_base, (Q, 128), (128, 1),
                                   (first_query + row, 0), (BQ, 128), (1, 0)))
    q_range = tl.arange(0, BQ)
    k_range = tl.arange(0, BK)
    q_step = tl.load(qs + head * Q + first_query + row + q_range)
    if STABLE:
        peak = tl.full((BQ,), -30000.0, tl.float32)
    else:
        peak = tl.full((BQ,), ANCHOR, tl.float32)
    mass = tl.zeros((BQ,), tl.float32)
    if KEY_FIRST:
        y = tl.zeros((128, BQ), tl.float32)
    else:
        y = tl.zeros((BQ, 128), tl.float32)
    k_ptr = tl.make_block_ptr(k + kv_head * K * 128, (K, 128), (128, 1),
                               (begin, 0), (BK, 128), (1, 0))

    for i in range(GROUP):
        col = begin + i * BK
        kval = tl.load(k_ptr)
        k_step = tl.load(ks + kv_head * K + col + k_range)
        if TAIL:
            mask_offset = ((block * TAIL_SPLITS + mask_split) * GROUP + i) * BQ * BK
            if KEY_FIRST:
                mask = tl.load(tl.make_block_ptr(masks + mask_offset, (BK, BQ), (BQ, 1),
                                                  (0, 0), (BK, BQ), (1, 0)))
            else:
                mask = tl.load(tl.make_block_ptr(masks + mask_offset, (BQ, BK), (BK, 1),
                                                  (0, 0), (BQ, BK), (1, 0)))
        if KEY_FIRST:
            raw = tl.dot(kval, tl.trans(x), out_dtype=tl.int32)
            logits = (raw.to(tl.float32) * q_step[None, :]) * k_step[:, None]
            if TAIL and (STABLE or not MASK_AFTER_EXP):
                logits += (mask - 1.0) * 10000.0
            if STABLE:
                next_peak = tl.maximum(peak, tl.max(logits, axis=0))
                rescale = tl.exp(peak - next_peak)
                y *= rescale[None, :]
                mass *= rescale
                peak = next_peak
            probability = tl.exp(logits - peak[None, :])
            if TAIL:
                probability *= mask
            vv = tl.load(tl.make_block_ptr(v + kv_head * 128 * K, (128, K), (K, 1),
                                            (0, col), (128, BK), (1, 0)))
            y = tl.dot(vv, probability.to(tl.bfloat16), y, out_dtype=tl.float32)
            mass += tl.sum(probability, axis=0)
        else:
            raw = tl.dot(x, tl.trans(kval), out_dtype=tl.int32)
            logits = (raw.to(tl.float32) * q_step[:, None]) * k_step[None, :]
            if TAIL and (STABLE or not MASK_AFTER_EXP):
                logits += (mask - 1.0) * 10000.0
            if STABLE:
                next_peak = tl.maximum(peak, tl.max(logits, axis=1))
                rescale = tl.exp(peak - next_peak)
                y *= rescale[:, None]
                mass *= rescale
                peak = next_peak
            shifted = logits - peak[:, None]
            if not STABLE and not NATIVE_RANGE:
                shifted = tl.maximum(tl.minimum(shifted, 44.0), -70.0)
            probability = tl.exp(shifted)
            if TAIL:
                probability *= mask
            if PACK_VALUE:
                offset = kv_head * K * 128 + col * 128
                packed_value = tl.load(tl.make_block_ptr(
                    v + offset, (128, BK), (BK, 1), (0, 0), (128, BK), (1, 0)))
                vv = tl.trans(packed_value)
            else:
                vv = tl.load(tl.make_block_ptr(v + kv_head * K * 128, (K, 128), (128, 1),
                                                (col, 0), (BK, 128), (1, 0)))
            y = tl.dot(probability.to(tl.bfloat16), vv, y, out_dtype=tl.float32)
            mass += tl.sum(probability, axis=1)
        k_ptr = tl.advance(k_ptr, (BK, 0))
    output_head = output_window * 32 + head
    row_id = (output_head * SPLITS + split) * WIN + row + q_range
    tl.store(peaks + row_id, peak)
    tl.store(masses + row_id, mass)
    dst = tl.make_block_ptr(partial + output_head * WIN * SPLITS * 128, (WIN, SPLITS * 128),
                             (SPLITS * 128, 1), (row, split * 128), (BQ, 128), (1, 0))
    if KEY_FIRST:
        tl.store(dst, tl.trans(y))
    else:
        tl.store(dst, y)


@triton.jit
def _paired_weights(raw, query_step, key_step,
                    KEY_FIRST: tl.constexpr, NATIVE_RANGE: tl.constexpr,
                    AFFINE: tl.constexpr, ANCHOR: tl.constexpr, BASE2: tl.constexpr=False):
    raw = raw.to(tl.float32)
    if KEY_FIRST:
        shifted = (raw * query_step[None, :]) * key_step[:, None]
    elif AFFINE == "colfirst":
        shifted = (raw * key_step[None, :]) * query_step[:, None]
    elif AFFINE == "outer":
        shifted = raw * (query_step[:, None] * key_step[None, :])
    elif AFFINE == "twocol":
        by_query = tl.trans(raw) * query_step[None, :]
        shifted = tl.trans(by_query) * key_step[None, :]
    elif AFFINE == "panel":
        q: tl.constexpr = raw.shape[0]
        k: tl.constexpr = raw.shape[1]
        ar = tl.reshape(raw, (q // 16, 16, k))
        aq = tl.reshape(query_step, (q // 16, 16))
        shifted = tl.reshape((ar * aq[:, :, None]) * key_step[None, None, :], (q, k))
    else:
        shifted = (raw * query_step[:, None]) * key_step[None, :]
    if ANCHOR != 0.0:
        shifted -= ANCHOR
    if not NATIVE_RANGE:
        shifted = tl.maximum(tl.minimum(shifted, 44.0), -70.0)
    return tl.exp2(shifted) if BASE2 else tl.exp(shifted)


@triton.jit
def _pair_store(partial, peaks, masses, y, mass, head, row, split,
                SPLITS: tl.constexpr, WIN: tl.constexpr, BQ: tl.constexpr,
                KEY_FIRST: tl.constexpr, ANCHOR: tl.constexpr):
    where = (head * SPLITS + split) * WIN + row + tl.arange(0, BQ)
    tl.store(peaks + where, ANCHOR)
    tl.store(masses + where, mass)
    dst = tl.make_block_ptr(partial + head * WIN * SPLITS * 128,
                             (WIN, SPLITS * 128), (SPLITS * 128, 1),
                             (row, split * 128), (BQ, 128), (1, 0))
    if KEY_FIRST:
        tl.store(dst, tl.trans(y))
    else:
        tl.store(dst, y)


@triton.jit
def _paired_band(q, k, v, qs, ks, partial, peaks, masses,
                 Q: tl.constexpr, K: tl.constexpr, WIN: tl.constexpr, FIRST,
                 SPLITS: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
                 GROUP: tl.constexpr, HEAD_PAIR: tl.constexpr, INTERLEAVE: tl.constexpr,
                 KEY_FIRST: tl.constexpr, NATIVE_RANGE: tl.constexpr, EARLY_MASS: tl.constexpr,
                 AFFINE: tl.constexpr, ANCHOR: tl.constexpr, LATE_MASS: tl.constexpr,
                 SPLIT_BASE=0, KEY_START=0, USE_KEY_START: tl.constexpr=False, BASE2: tl.constexpr=False):
    block = tl.program_id(0)
    h = tl.program_id(1)
    split = tl.program_id(2) + SPLIT_BASE
    if HEAD_PAIR:
        h0, h1 = h * 2, h * 2 + 1
        row0, row1 = block * BQ, block * BQ
    else:
        h0, h1 = h, h
        row0, row1 = block * BQ * 2, block * BQ * 2 + BQ
    kv_head = h0 // 8
    x0 = tl.load(tl.make_block_ptr(q + h0 * Q * 128, (Q, 128), (128, 1), (FIRST + row0, 0), (BQ, 128), (1, 0)))
    x1 = tl.load(tl.make_block_ptr(q + h1 * Q * 128, (Q, 128), (128, 1), (FIRST + row1, 0), (BQ, 128), (1, 0)))
    q_rng = tl.arange(0, BQ)
    k_rng = tl.arange(0, BK)
    qs0 = tl.load(qs + h0 * Q + FIRST + row0 + q_rng)
    qs1 = tl.load(qs + h1 * Q + FIRST + row1 + q_rng)
    if BASE2:
        qs0 *= 1.4426950408889634
        qs1 *= 1.4426950408889634
    if LATE_MASS:
        # Keep FP32 lanes until the key band is complete.
        sum0 = tl.zeros((BQ, BK), tl.float32)
        sum1 = tl.zeros((BQ, BK), tl.float32)
    else:
        sum0 = tl.zeros((BQ,), tl.float32)
        sum1 = tl.zeros((BQ,), tl.float32)
    if KEY_FIRST:
        y0 = tl.zeros((128, BQ), tl.float32)
        y1 = tl.zeros((128, BQ), tl.float32)
    else:
        y0 = tl.zeros((BQ, 128), tl.float32)
        y1 = tl.zeros((BQ, 128), tl.float32)
    start = KEY_START if USE_KEY_START else split * GROUP * BK
    kp = tl.make_block_ptr(k + kv_head * K * 128, (K, 128), (128, 1),
                           (start, 0), (BK, 128), (1, 0))
    for i in range(GROUP):
        position = start + i * BK
        kv = tl.load(kp)
        step = tl.load(ks + kv_head * K + position + k_rng)
        if KEY_FIRST:
            vt = tl.load(tl.make_block_ptr(v + kv_head * K * 128, (128, K), (K, 1),
                                           (0, position), (128, BK), (1, 0)))
            raw0 = tl.dot(kv, tl.trans(x0), out_dtype=tl.int32)
            if INTERLEAVE:
                raw1 = tl.dot(kv, tl.trans(x1), out_dtype=tl.int32)
            p0 = _paired_weights(raw0, qs0, step, True, NATIVE_RANGE, AFFINE, ANCHOR, BASE2)
            if EARLY_MASS:
                sum0 += tl.sum(p0, axis=0)
            y0 = tl.dot(vt, p0.to(tl.bfloat16), y0, out_dtype=tl.float32)
            if not INTERLEAVE:
                raw1 = tl.dot(kv, tl.trans(x1), out_dtype=tl.int32)
            p1 = _paired_weights(raw1, qs1, step, True, NATIVE_RANGE, AFFINE, ANCHOR, BASE2)
            if EARLY_MASS:
                sum1 += tl.sum(p1, axis=0)
            y1 = tl.dot(vt, p1.to(tl.bfloat16), y1, out_dtype=tl.float32)
            if not EARLY_MASS:
                sum0 += tl.sum(p0, axis=0)
                sum1 += tl.sum(p1, axis=0)
        else:
            vt = tl.load(tl.make_block_ptr(v + kv_head * K * 128, (K, 128), (128, 1),
                                           (position, 0), (BK, 128), (1, 0)))
            raw0 = tl.dot(x0, tl.trans(kv), out_dtype=tl.int32)
            if INTERLEAVE:
                raw1 = tl.dot(x1, tl.trans(kv), out_dtype=tl.int32)
            p0 = _paired_weights(raw0, qs0, step, False, NATIVE_RANGE, AFFINE, ANCHOR, BASE2)
            if EARLY_MASS:
                sum0 += tl.sum(p0, axis=1)
            y0 = tl.dot(p0.to(tl.bfloat16), vt, y0, out_dtype=tl.float32)
            if not INTERLEAVE:
                raw1 = tl.dot(x1, tl.trans(kv), out_dtype=tl.int32)
            p1 = _paired_weights(raw1, qs1, step, False, NATIVE_RANGE, AFFINE, ANCHOR, BASE2)
            if EARLY_MASS:
                sum1 += tl.sum(p1, axis=1)
            y1 = tl.dot(p1.to(tl.bfloat16), vt, y1, out_dtype=tl.float32)
            if LATE_MASS:
                sum0 += p0
                sum1 += p1
            elif not EARLY_MASS:
                sum0 += tl.sum(p0, axis=1)
                sum1 += tl.sum(p1, axis=1)
        kp = tl.advance(kp, (BK, 0))
    if LATE_MASS:
        mass0 = tl.sum(sum0, axis=1)
        mass1 = tl.sum(sum1, axis=1)
    else:
        mass0, mass1 = sum0, sum1
    _pair_store(partial, peaks, masses, y0, mass0, h0, row0, split, SPLITS, WIN, BQ, KEY_FIRST, ANCHOR)
    _pair_store(partial, peaks, masses, y1, mass1, h1, row1, split, SPLITS, WIN, BQ, KEY_FIRST, ANCHOR)


@triton.jit
def _stacked_history(q, k, v, q_steps, k_steps, qpanel, kpanel, partial, peaks, masses,
                     Q: tl.constexpr, K: tl.constexpr, WIN: tl.constexpr, FIRST,
                     SPLITS: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
                     GROUP: tl.constexpr, SPLIT_BASE, KEY_START, USE_KEY_START: tl.constexpr, FACTOR: tl.constexpr,
                     LATE: tl.constexpr, FSTORED: tl.constexpr, KEY_MAJOR: tl.constexpr,
                     KEY_PV: tl.constexpr, NESTED_MASS: tl.constexpr, DEFER_MASS: tl.constexpr,
                     COL_FIRST: tl.constexpr, EARLY_VALUE: tl.constexpr = False,
                     WINDOW_GRID: tl.constexpr = False):
    block = tl.program_id(0)
    head_pair = tl.program_id(1)
    if WINDOW_GRID:
        tl.static_assert(SPLITS == 1 and USE_KEY_START and EARLY_VALUE)
        window_slot = tl.program_id(2)
        first_query = FIRST + window_slot * WIN
        steps = (K - Q + first_query) // BK
        split = 0
    else:
        first_query = FIRST
        steps = GROUP
        split = tl.program_id(2) + SPLIT_BASE
    kv_head = head_pair // 4
    row = block * BQ
    packed_tile = head_pair * (Q // BQ) + (first_query // BQ) + block
    query = tl.load(tl.make_block_ptr(
        q + packed_tile * 2 * BQ * 128, (2 * BQ, 128), (128, 1),
        (0, 0), (2 * BQ, 128), (1, 0)))
    if FACTOR:
        q_block = tl.make_block_ptr(qpanel + packed_tile * 2 * BQ * FSTORED,
                          (2*BQ,FSTORED),(FSTORED,1),(0,0),(2*BQ,FACTOR),(1,0))
        if FSTORED == FACTOR:
            fq = tl.load(q_block)
        else:
            fq = tl.load(q_block,boundary_check=(1,),padding_option="zero")
    else:
        step_q = tl.load(q_steps + packed_tile * 2 * BQ + tl.arange(0, 2 * BQ))
    if not FACTOR:
        key_lane = tl.arange(0, BK)
    position = KEY_START if USE_KEY_START else split * GROUP * BK
    key = tl.make_block_ptr(k + kv_head * K * 128, (K, 128), (128, 1),
                           (position, 0), (BK, 128), (1, 0))
    if KEY_PV:
        value = tl.make_block_ptr(v + kv_head * K * 128, (128, K), (K, 1),
                                 (0, position), (128, BK), (1, 0))
        numerator = tl.zeros((128, 2 * BQ), tl.float32)
    else:
        value = tl.make_block_ptr(v + kv_head * K * 128, (K, 128), (128, 1),
                                 (position, 0), (BK, 128), (1, 0))
        numerator = tl.zeros((2 * BQ, 128), tl.float32)
    if FACTOR:
        kf = tl.make_block_ptr(kpanel + kv_head * K * FSTORED,(K,FSTORED),(FSTORED,1),
                              (position,0),(BK,FACTOR),(1,0))
    if LATE:
        if KEY_MAJOR:
            mass_lanes = tl.zeros((BK, 2 * BQ), tl.float32)
        else:
            mass_lanes = tl.zeros((2 * BQ, BK), tl.float32)
    else:
        mass_lanes = tl.zeros((2 * BQ,),tl.float32)
    for part in range(steps):
        if EARLY_VALUE:
            v_tile = tl.load(value)
        k_tile = tl.load(key)
        if KEY_MAJOR:
            raw = tl.dot(k_tile, tl.trans(query), out_dtype=tl.int32)
        else:
            raw = tl.dot(query, tl.trans(k_tile), out_dtype=tl.int32)
        if FACTOR:
            if FSTORED == FACTOR:
                fk = tl.load(kf)
            else:
                fk = tl.load(kf,boundary_check=(1,),padding_option="zero")
            if KEY_MAJOR:
                coefficient = tl.dot(fk, tl.trans(fq), out_dtype=tl.float32)
            else:
                coefficient = tl.dot(fq, tl.trans(fk), out_dtype=tl.float32)
            probability = tl.exp(raw.to(tl.float32)*coefficient)
            kf = tl.advance(kf,(BK,0))
        else:
            step_k = tl.load(k_steps + kv_head * K + position + part * BK + key_lane)
            if KEY_MAJOR:
                if COL_FIRST:
                    logits = (raw.to(tl.float32) * step_k[:, None]) * step_q[None, :]
                else:
                    logits = (raw.to(tl.float32) * step_q[None, :]) * step_k[:, None]
                probability = tl.exp(logits)
            else:
                probability = tl.exp((raw.to(tl.float32) * step_q[:, None]) * step_k[None, :])
        if not DEFER_MASS:
            if LATE:
                mass_lanes += probability
            elif KEY_MAJOR:
                if NESTED_MASS:
                    strips = tl.reshape(probability, (BK // 32, 32, 2 * BQ))
                    mass_lanes += tl.sum(tl.sum(strips, axis=1), axis=0)
                else:
                    mass_lanes += tl.sum(probability, axis=0)
            else:
                mass_lanes += tl.sum(probability, axis=1)
        if KEY_MAJOR != KEY_PV:
            pv_input = tl.trans(probability.to(tl.bfloat16))
        else:
            pv_input = probability.to(tl.bfloat16)
        if not EARLY_VALUE:
            v_tile = tl.load(value)
        if KEY_PV:
            numerator = tl.dot(v_tile, pv_input, numerator, out_dtype=tl.float32)
            value = tl.advance(value, (0, BK))
        else:
            numerator = tl.dot(pv_input, v_tile, numerator, out_dtype=tl.float32)
            value = tl.advance(value, (BK, 0))
        if DEFER_MASS:
            if LATE:
                mass_lanes += probability
            elif KEY_MAJOR:
                if NESTED_MASS:
                    strips = tl.reshape(probability, (BK // 32, 32, 2 * BQ))
                    mass_lanes += tl.sum(tl.sum(strips, axis=1), axis=0)
                else:
                    mass_lanes += tl.sum(probability, axis=0)
            else:
                mass_lanes += tl.sum(probability, axis=1)
        key = tl.advance(key, (BK, 0))
    if WINDOW_GRID:
        pair_tile = (window_slot * 16 + head_pair) * (WIN // BQ) + block
    else:
        pair_tile = head_pair * (WIN // BQ) + block
    row = tl.arange(0, 2 * BQ)
    mass_base = (pair_tile * SPLITS + split) * 2 * BQ
    if LATE:
        if KEY_MAJOR:
            denominator = tl.sum(mass_lanes, axis=0)
        else:
            denominator = tl.sum(mass_lanes, axis=1)
    else:
        denominator = mass_lanes
    tl.store(masses + mass_base + row,denominator)

    base = partial + pair_tile * 2 * BQ * SPLITS * 128
    if KEY_PV:
        dst = tl.make_block_ptr(
            base, (SPLITS * 128, 2 * BQ), (2 * BQ, 1),
            (split * 128, 0), (128, 2 * BQ), (1, 0))
    else:
        dst = tl.make_block_ptr(
            base, (2 * BQ, SPLITS * 128), (SPLITS * 128, 1),
            (0, split * 128), (2 * BQ, 128), (1, 0))
    tl.store(dst, numerator)


@lru_cache(maxsize=32)
def _cached_mask(offset, win, bq, bk, groups, steps, key_first, device):
    q_pos = (offset + torch.arange(win, device="cpu")).view(win // bq, 1, 1, bq, 1)
    k_pos = torch.arange(groups * steps * bk, device="cpu").view(1, groups, steps, 1, bk)
    valid = q_pos >= k_pos
    if key_first:
        valid = valid.transpose(-1, -2)
    return valid.float().contiguous().to(device)


def build(q, k, v, qs, ks, bq, bk, win, group, stable, key_first, stage=1, output=None, native_range=False, trim_tail=False, cache_masks=False, pack_value=False, pair=None, interleave=False, early_mass=False, affine="control", anchor=6.0, mask_after_exp=False, head_guard=None, late_mass=False, direct_merge=False, history_tile=None, fold_visible=False, history_schedule="paired", factor_panels=None, stacked_late=True, stacked_key_major=False, window_guard=False, stacked_reverse_pv=False, nested_mass=False, defer_mass=False, k_scale_first=False):
    heads, nq, width = q.shape
    nk = k.size(1)
    assert heads == 32 and width == 128 and nq % win == win % bq == nk % (bk * group) == 0
    assert not late_mass or (pair == "head" and interleave and not key_first and not early_mass)
    prefix = nk - nq
    mass_units = math.exp(6.0 - anchor)
    span = bk * group
    history_bq, history_bk = history_tile or (bq, bk)
    assert win % history_bq == 0 and span % history_bk == 0
    history_group = span // history_bk
    if key_first:
        vt = v.transpose(1, 2).contiguous()
    elif pack_value:
        vt = v.reshape(v.shape[0], nk // bk, bk, width).transpose(2, 3).contiguous()
    else:
        vt = v
    query_step = (qs * 160000.0).contiguous()
    assert history_schedule in ("paired", "stacked", "exp2")
    if history_schedule != "paired":
        assert pair == "head" and interleave and not key_first and late_mass and native_range and anchor == 0.0
    panel_width = 0
    packed_qfactor, kpanel = query_step, ks
    stack_value_major = stacked_key_major != stacked_reverse_pv
    if history_schedule == "stacked":
        q_source = q.reshape(heads // 2, 2, nq // history_bq, history_bq, width).transpose(1, 2)
        step_source = query_step.reshape(heads // 2, 2, nq // history_bq, history_bq).transpose(1, 2)
        packed_q = torch.empty(q_source.shape, device=q.device, dtype=q.dtype)
        packed_steps = torch.empty(step_source.shape, device=q.device, dtype=query_step.dtype)
        if factor_panels is not None:
            qp,kpanel = factor_panels
            panel_width = qp.size(-1)
            f_source = qp.reshape(heads//2,2,nq//history_bq,history_bq,panel_width).transpose(1,2)
            packed_qfactor = torch.empty(f_source.shape,device=q.device,dtype=qp.dtype)
        packed_q.copy_(q_source)
        history_value = vt.transpose(1, 2).contiguous() if stack_value_major else vt
        if panel_width:
            packed_qfactor.copy_(f_source)
        else:
            packed_steps.copy_(step_source)

    splits = nk // span
    part = torch.empty((heads, win, splits, width), device=q.device, dtype=torch.float32)
    peaks = torch.empty((heads, splits, win), device=q.device, dtype=torch.float32)
    masses = torch.empty_like(peaks)
    if history_schedule == "stacked":
        packed_partial = torch.empty_like(part)
        packed_masses = torch.empty_like(masses)
    if direct_merge:
        assert not stable and head_guard is not None
        inverse = torch.empty((heads, win), device=q.device, dtype=torch.float32)
    if output is None:
        output = torch.empty((nq, heads, width), device=q.device, dtype=torch.bfloat16)
    assert direct_merge or window_guard
    guard = torch.empty((nq // win,), device=q.device, dtype=torch.bool) if window_guard else None
    options = dict(exp_range="-72:48", isCloseMemoryAsync=stage==1, num_stages=stage,
                   enable_fp_fusion=False)
    shape_masks = {}
    tail_options = dict(options, isCloseMemoryAsync=True, num_stages=1) if trim_tail else options
    boundary = []
    for first in range(0, nq, win):
        left = (prefix + first) // span
        active = triton.cdiv(prefix + first + win, span)
        offset = (prefix + first) % span
        fold = fold_visible and left > 0 and offset > 0 and active == left + 1
        tail_groups = active - left
        if fold:
            assert offset % history_bk == 0 and win % bk == 0 and pair == "head"
            key = (0, 1, win // bk)
        else:
            steps = triton.cdiv(offset + win, bk) if trim_tail and tail_groups == 1 else group
            key = (offset, tail_groups, steps)
        boundary.append((first, left, active, key, offset if fold else 0))
        if key not in shape_masks:
            offset, tail_groups, steps = key
            if cache_masks:
                shape_masks[key] = _cached_mask(offset, win, bq, bk, tail_groups,
                                                steps, key_first, q.device)
            else:
                q_pos = (offset + torch.arange(win, device=q.device)).view(win // bq, 1, 1, bq, 1)
                k_pos = torch.arange(tail_groups * steps * bk, device=q.device).view(1, tail_groups, steps, 1, bk)
                keep = q_pos >= k_pos
                if key_first:
                    keep = keep.transpose(-1, -2)
                shape_masks[key] = keep.float().contiguous()

    def launch_history(grid, first, active, key_tiles, split_base=0, key_start=0,
                       use_key_start=False):
        if history_schedule == "stacked":
            return _stacked_history[grid](
                packed_q, k, history_value, packed_steps, ks, packed_qfactor, kpanel,
                packed_partial, peaks, packed_masses, nq, nk, win, first,
                active, history_bq, history_bk, key_tiles, split_base, key_start, use_key_start,
                max(16, panel_width) if panel_width else 0, stacked_late, panel_width,
                stacked_key_major, stack_value_major, nested_mass, defer_mass, k_scale_first, **options)
        return _paired_band[grid](
            q, k, vt, query_step, ks, part, peaks, masses, nq, nk, win, first, active,
            history_bq, history_bk, key_tiles, pair == "head", interleave, key_first,
            native_range, early_mass, affine, anchor, late_mass, split_base,
            key_start, use_key_start, BASE2=history_schedule == "exp2", **options)

    def call(selection=None, single=False, prepare=False):
        if prepare and history_schedule == "stacked" and selection in (None, "resident"):
            packed_q.copy_(q_source)
            if stack_value_major:
                history_value.copy_(vt.transpose(1, 2))
            if panel_width:
                packed_qfactor.copy_(f_source)
            else:
                packed_steps.copy_(step_source)
        launches = []
        windows = boundary[-1:] if single else boundary
        for first,left,active,key,folded in windows:
            mask=shape_masks[key]
            tail_steps=key[2]
            if selection in (None, "resident"):
                regular = left - int(folded > 0)
                if regular:
                    if pair:
                        history_grid = ((win // history_bq, heads // 2, regular) if pair == "head"
                                        else (win // (2 * history_bq), heads, regular))
                        launches.append(launch_history(history_grid, first, active, history_group))
                    else:
                        launches.append(_band[(win // bq, heads, left)](
                            q, k, vt, query_step, ks, mask, part, peaks, masses, nq, nk,
                            win, first, active, 0, active-left, bq, bk, group, False, stable, key_first,
                            native_range, span, pack_value, anchor, mask_after_exp, **options))
                if folded:
                    launches.append(launch_history(
                        (win // history_bq, heads // 2, 1), first, active,
                        history_group + folded // history_bk, regular, regular * span, True))
                launches.append(_band[(win // bq, heads, active-left)](
                    q, k, vt, query_step, ks, mask, part, peaks, masses, nq, nk,
                    win, first, active, left, active-left, bq, bk, tail_steps, True, stable, key_first, native_range, span, pack_value, anchor, mask_after_exp,
                    prefix + first if folded else 0, bool(folded), **tail_options))
            if selection in (None, "merge"):
                if direct_merge:
                    flags = head_guard[first // win]
                    if history_schedule == "stacked" and left:
                        scan_mixed_mass[(heads,)](packed_masses,masses,inverse,flags,win,history_bq,
                                      active,left,1.e-20*mass_units,1.e19*mass_units,enable_fp_fusion=False)
                        merge_mixed_partial[(win*128//4096,heads)](
                            packed_partial,part,inverse,output,win,first,history_bq,active,left,
                            4096,stack_value_major,enable_fp_fusion=False)
                    else:
                        scan_direct_mass[(heads,)](
                            masses, inverse, flags, win, active, 1.e-20 * mass_units,
                            1.e19 * mass_units, enable_fp_fusion=False)
                        merge_direct[(win * 128 // 4096, heads)](
                            part, inverse, output, win, first, active, 4096, enable_fp_fusion=False)
                    if window_guard:
                        guard[first // win].copy_(flags.any())
                    continue
                den = masses.reshape(-1)[:heads * active * win].view(heads, active, win)
                if stable:
                    peak_by_split = peaks.reshape(-1)[:heads * active * win].view_as(den)
                    factor = (peak_by_split - peak_by_split.amax(1, keepdim=True)).exp()
                    weight = factor / (factor * den).sum(1, keepdim=True).clamp_min(1.e-20)
                else:
                    total = den.sum(dim=1, keepdim=True)
                    bad = (~torch.isfinite(total) | (total < 1.e-20 * mass_units) | (total > 1.e19 * mass_units))
                    if head_guard is None:
                        guard[first // win].copy_(bad.any())
                    else:
                        flagged = bad.any(dim=2).flatten()
                        head_guard[first // win].copy_(flagged)
                        guard[first // win].copy_(flagged.any())
                    weight = total.clamp_min(1.e-20 * mass_units).reciprocal().expand_as(den)
                combine_partial[(win * 128 // 4096, heads)](
                    part, weight.transpose(1, 2).contiguous(), output, nq, win, first, active, 4096,
                    enable_fp_fusion=False)
        return launches
    return call, output, guard

