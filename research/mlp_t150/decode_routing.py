"""Single-request router ablations. Preserve TopK order and normalization contract."""

import torch
import triton
import triton.language as tl
from triton.language.extra.corex import libdevice


@triton.jit
def _normalize_8(src, dst, ORDER: tl.constexpr):
    i = tl.arange(0, 8)
    x = tl.load(src + i)
    if ORDER == 0:
        z = tl.sum(x, 0)
    elif ORDER == 1:
        z = tl.load(src)
        for j in tl.static_range(1, 8):
            z = z + tl.load(src + j)
    else:
        a = tl.load(src) + tl.load(src + 4)
        b = tl.load(src + 1) + tl.load(src + 5)
        c = tl.load(src + 2) + tl.load(src + 6)
        d = tl.load(src + 3) + tl.load(src + 7)
        z = (a + c) + (b + d)
    tl.store(dst + i, x / z)


@triton.jit
def _top_logits(scores, weights, indices, SOFTMAX: tl.constexpr):
    cols = tl.arange(0, 128)
    val = tl.load(scores + cols).to(tl.float32)
    x = tl.exp(val - tl.max(val, 0))
    if SOFTMAX:
        x = x / tl.sum(x, 0)
    out = tl.arange(0, 8)
    vals = tl.full((8,), 0.0, tl.float32)
    ids = tl.full((8,), 0, tl.int32)
    for j in tl.static_range(8):
        maximum, index = tl.max(
            x, 0, return_indices=True, return_indices_tie_break_left=True
        )
        vals = tl.where(out == j, maximum, vals)
        ids = tl.where(out == j, index, ids)
        x = tl.where(cols == index, -1.0, x)
    tl.store(weights + out, vals / tl.sum(vals, 0))
    tl.store(indices + out, ids)


def normalize(w, order=0):
    y = torch.empty_like(w)
    _normalize_8[(1,)](w, y, order, num_warps=1, enable_fp_fusion=False)
    return y


def direct(scores, softmax=False):
    w = torch.empty((1, 8), device=scores.device, dtype=torch.float32)
    ids = torch.empty_like(w, dtype=torch.int32)
    _top_logits[(1,)](scores, w, ids, softmax, num_warps=1, enable_fp_fusion=False)
    return w, ids


@triton.jit
def _top_matched(scores, weights, indices, LAYOUT: tl.constexpr, EXP: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, 128)
    val = tl.load(scores + row * 128 + cols).to(tl.float32)
    center = val - tl.max(val, 0)
    if EXP:
        x = libdevice.exp(center)
    else:
        x = tl.exp(center)
    if LAYOUT == 0:
        denom = tl.sum(x, 0)
    else:
        lo, hi = tl.split(tl.reshape(x, (64, 2)))
        a, c = tl.split(tl.reshape(lo, (32, 2)))
        b, d = tl.split(tl.reshape(hi, (32, 2)))
        denom = tl.sum(((a + b) + c) + d, 0)
    score = x * (1.0 / denom)
    out = tl.arange(0, 8)
    vals = tl.full((8,), 0.0, tl.float32)
    ids = tl.full((8,), 0, tl.int32)
    for j in tl.static_range(8):
        if LAYOUT == 2:
            # All probabilities are non-negative. An integer key implements the same
            # order with an explicit low-index tie break, with no discarded bits.
            key = score.to(tl.int32, bitcast=True).to(tl.int64) * 128 + (127 - cols).to(
                tl.int64
            )
            m = tl.max(key, 0)
            index = 127 - (m.to(tl.int32) & 127)
            maximum = (m >> 7).to(tl.int32).to(tl.float32, bitcast=True)
        else:
            maximum, index = tl.max(
                score, 0, return_indices=True, return_indices_tie_break_left=True
            )
        vals = tl.where(out == j, maximum, vals)
        ids = tl.where(out == j, index, ids)
        score = tl.where(cols == index, -1.0, score)
    tl.store(weights + row * 8 + out, vals / tl.sum(vals, 0))
    tl.store(indices + row * 8 + out, ids)


def matched(scores, layout=1, exp=True):
    assert scores.shape[-1] == 128 and scores.is_contiguous()
    w = torch.empty((scores.shape[0], 8), device=scores.device, dtype=torch.float32)
    ids = torch.empty_like(w, dtype=torch.int32)
    _top_matched[(len(scores),)](
        scores, w, ids, layout, exp, num_warps=1, enable_fp_fusion=False
    )
    return w, ids


def install(mode):
    """Only override the model's renormalized, unbiased 8-of-128 routing."""
    from vllm_fl.ops.fused_moe import router

    original = router.fused_topk
    assert mode in ("decode", "both", "prefill")

    def routed(hidden_states, gating_output, topk, renormalize, indices_type=None):
        n = gating_output.shape[0]
        if (n == 1 and mode in ("decode", "both")) or (
            n == 8192 and mode in ("prefill", "both")
        ):
            if (
                not renormalize
                or topk != 8
                or gating_output.shape != (n, 128)
                or indices_type not in (torch.int32, None)
                or gating_output.dtype != torch.bfloat16
            ):
                raise ValueError(
                    (
                        n,
                        topk,
                        renormalize,
                        gating_output.shape,
                        indices_type,
                        gating_output.dtype,
                    )
                )
            w, ids = matched(gating_output, 2)
            # Same ABI as FusedTopKRouterFL. This model discards token_expert_indices.
            return w, ids, torch.empty_like(ids)
        return original(hidden_states, gating_output, topk, renormalize, indices_type)

    router.fused_topk = routed
