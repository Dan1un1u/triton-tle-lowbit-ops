"""BW1000 8K-query INT8-QK / FP16-PV prefill with affine staged operands."""

import math

import torch
import triton
import triton.language as tl

from lowbit_ops.ops.attention.prefill_layout import complete_geometry, stage_prefill_pages


@triton.jit
def _hcu_paged_prefill(
    Q, QS, K, KS, V, Lengths, Offsets, Complete, Out,
    QUERIES: tl.constexpr, KEYS: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, SCALE_LOG2: tl.constexpr,
    TILED_VALUE: tl.constexpr, EARLY_VALUE: tl.constexpr,
    SKIP_PREFIX_MASK: tl.constexpr, ANCHOR_STEP: tl.constexpr,
    REVERSE: tl.constexpr,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    seq = tl.minimum(tl.maximum(tl.load(Lengths), 0), KEYS)
    start_q = tl.load(Offsets)
    end_q = tl.load(Offsets + 1)
    count = end_q - start_q
    metadata_valid = (start_q >= 0) & (end_q <= QUERIES) & (count > 0) & (count <= seq)
    first_row = block * BLOCK_Q
    rows = first_row + tl.arange(0, BLOCK_Q)
    token = start_q + rows // 8
    valid_row = metadata_valid & (rows // 8 < count)
    d = tl.arange(0, 128)
    q_row = head * (QUERIES * 8) + start_q * 8 + rows
    q = tl.load(Q + q_row[:, None] * 128 + d[None, :], valid_row[:, None], 0)
    qs = tl.load(QS + q_row, valid_row, 0) * SCALE_LOG2

    prefix = seq - count
    causal_limit = prefix + rows // 8
    last_key = tl.minimum(seq, prefix + (first_row + BLOCK_Q) // 8)
    last_key = tl.where(metadata_valid & (first_row // 8 < count), last_key, 0)
    complete = tl.load(Complete) != 0
    first_diagonal = (prefix + first_row // 8 + 1) // BLOCK_K * BLOCK_K
    anchor = tl.full((BLOCK_Q,), -float("inf"), tl.float32)
    mass = tl.zeros((BLOCK_Q,), tl.float32)
    if REVERSE:
        accum = tl.zeros((128, BLOCK_Q), tl.float32)
        REDUCTION: tl.constexpr = 0
    else:
        accum = tl.zeros((BLOCK_Q, 128), tl.float32)
        REDUCTION: tl.constexpr = 1

    for k0 in range(0, last_key, BLOCK_K):
        local = tl.arange(0, BLOCK_K)
        key = k0 + local
        k = tl.load(K + ((head * KEYS + key[:, None]) * 128 + d[None, :]))
        ks = tl.load(KS + head * KEYS + key)
        if TILED_VALUE:
            value_address = V + ((head * (KEYS // BLOCK_K) + k0 // BLOCK_K) * 128 + d[None, :]) * BLOCK_K + local[:, None]
        else:
            value_address = V + (head * 128 + d[None, :]) * KEYS + key[:, None]
        if EARLY_VALUE:
            value = tl.load(value_address)
        if REVERSE:
            dots = tl.dot(k, tl.trans(q), out_dtype=tl.int32)
            score = dots.to(tl.float32) * (ks[:, None] * qs[None, :])
        else:
            dots = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
            score = dots.to(tl.float32) * (qs[:, None] * ks[None, :])

        if SKIP_PREFIX_MASK:
            if not complete or k0 >= first_diagonal:
                keep = valid_row[:, None] & (ks[None, :] >= 0) & (key[None, :] <= causal_limit[:, None])
                if REVERSE:
                    keep = tl.trans(keep)
                score = tl.where(keep, score, -float("inf"))
        else:
            keep = valid_row[:, None] & (ks[None, :] >= 0) & (key[None, :] <= causal_limit[:, None])
            if REVERSE:
                keep = tl.trans(keep)
            score = tl.where(keep, score, -float("inf"))

        top = tl.max(score, axis=REDUCTION)
        if ANCHOR_STEP:
            # The exponent is nonpositive. Rebase only when a row exceeds its band.
            if tl.sum((top > anchor).to(tl.int32), axis=0) > 0:
                ceiling = tl.ceil(top * (1.0 / ANCHOR_STEP)) * ANCHOR_STEP
                new_anchor = tl.maximum(anchor, ceiling)
                finite = tl.where(new_anchor == -float("inf"), 0.0, new_anchor)
                history = tl.exp2(anchor - finite)
                if REVERSE:
                    accum *= history[None, :]
                else:
                    accum *= history[:, None]
                mass *= history
                anchor = new_anchor
            finite = tl.where(anchor == -float("inf"), 0.0, anchor)
        else:
            new_anchor = tl.maximum(anchor, top)
            finite = tl.where(new_anchor == -float("inf"), 0.0, new_anchor)
            history = tl.exp2(anchor - finite)
            if REVERSE:
                accum *= history[None, :]
            else:
                accum *= history[:, None]
            mass *= history
            anchor = new_anchor
        if REVERSE:
            weights = tl.exp2(score - finite[None, :])
        else:
            weights = tl.exp2(score - finite[:, None])
        mass += tl.sum(weights, axis=REDUCTION)
        if not EARLY_VALUE:
            value = tl.load(value_address)
        if REVERSE:
            accum = tl.dot(tl.trans(value), weights.to(tl.float16), accum)
        else:
            accum = tl.dot(weights.to(tl.float16), value, accum)

    # Rebased FP16 weights can sum to less than one.
    divisor = tl.where(mass > 0.0, mass, 1.0)
    if REVERSE:
        result = tl.trans(accum / divisor[None, :])
    else:
        result = accum / divisor[:, None]
    target = token * 32 + head * 8 + rows % 8
    tl.store(Out + target[:, None] * 128 + d[None, :], result, valid_row[:, None])


def prefill(
    q, k, v, table, lengths, offsets, *, keys, out, scale=None,
    block_q=128, block_k=64, warps=4, stages=1, tiled_value=False,
    early_value=False, skip_prefix_mask=False, anchor_step=0, reverse=False,
    kpack=1,
):
    """Use the existing paged-cache writer and FP16 V materialization."""
    if (tuple(q.codes.shape) != (8192, 32, 128) or tuple(table.shape[:1]) != (1,)
            or k.codes.shape[1:] != (64, 4, 128) or keys % block_k != 0
            or not 8192 <= keys <= table.size(1) * 64):
        raise ValueError("BW1000 prefill requires an aligned single 8K query chunk")
    if q.bits != 8 or k.bits != 8 or v.bits != 8 or out.shape != q.codes.shape or not out.is_contiguous():
        raise ValueError("BW1000 prefill expects signed INT8 Q/K/V and a contiguous floating output")
    q_code = q.codes.reshape(8192, 4, 8, 128).permute(1, 0, 2, 3).contiguous()
    q_scale = q.scales.reshape(8192, 4, 8).transpose(0, 1).contiguous()
    key, value, scale_k, capacity = stage_prefill_pages(
        k, v, table, lengths, keys, block_k, tiled_values=tiled_value,
    )
    full = complete_geometry(table, lengths, offsets, keys, 8192, 64, k.codes.shape[0])
    log2 = (128 ** -.5 if scale is None else scale) * math.log2(math.e)
    _hcu_paged_prefill[(triton.cdiv(8192 * 8, block_q), 4)](
        q_code, q_scale, key, scale_k, value, lengths, offsets, full, out,
        8192, capacity, block_q, block_k, log2, tiled_value, early_value,
        skip_prefix_mask, anchor_step, reverse, num_warps=warps, num_stages=stages, kpack=kpack,
    )
    return out
