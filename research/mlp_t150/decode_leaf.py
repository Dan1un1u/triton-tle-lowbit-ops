"""Critical-path experiments for the two non-matrix Decode kernels.

Keep the complete FP32 Softmax row and the exact reduction tree.  Mode 1
certifies a packed 32-bit top-eight *after* the comparison network.  Mode 2
uses a 64-bit sorting network for the slow path.  Mode 3 is a 64-bit bitonic control.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.corex import libdevice
import top8
import rounding
import router_split
from portable.swiglu import _swiglu_codes


@triton.jit
def _after(score, lower, MODE: tl.constexpr):
    if MODE == 3:
        vals, ids = top8._select(score, True, False, 0)
        safe = tl.full((), 0, tl.int32)
    else:
        # q == lower and all clamped values are ambiguous. Test the
        # returned minimum. Ties on the boundary require the slow path.
        v, idx = top8._select(score, True, True, lower)
        good = tl.min(v.to(tl.int32, bitcast=True), 0) > lower
        if good:
            vals, ids = v, idx
        else:
            if MODE == 2:
                vals, ids = top8._select(score, True, False, 0)
            else:
                vals, ids = top8._select(score, False, False, 0)
        safe = good.to(tl.int32)
    return vals, ids, safe


@triton.jit
def _rank_after(X, L, W, Indices, Valid, MODE: tl.constexpr, PARTIAL: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    if PARTIAL:
        src = X + row * 2048 + col
        z = tl.load(src)
        for j in tl.static_range(1, 16):
            z += tl.load(src + j * 128)
        saved = z.to(tl.bfloat16)
        tl.store(L + row * 128 + col, saved)
    else:
        saved = tl.load(X + row * 128 + col)
    v = saved.to(tl.float32)
    x = libdevice.exp(v - tl.max(v, 0))
    lo, hi = tl.split(tl.reshape(x, (64, 2)))
    a, c = tl.split(tl.reshape(lo, (32, 2)))
    b, d = tl.split(tl.reshape(hi, (32, 2)))
    inv = 1.0 / tl.sum(((a + b) + c) + d, 0)
    score = x * inv
    lower = inv.to(tl.int32, bitcast=True) - 0x1FFFFFF
    vals, ids, safe = _after(score, lower, MODE)
    den = top8._tree(vals)
    dst = row * 8 + tl.arange(0, 8)
    tl.store(W + dst, vals / den)
    tl.store(Indices + dst, ids)
    if Valid is not None:
        tl.store(Valid + row, safe)


def rank(x, mode, coef=None, report=False):
    n = len(x)
    p = x if coef is None else router_split.partials(x, coef)
    w = torch.empty((n, 8), dtype=torch.float32, device=x.device)
    ids = torch.empty_like(w, dtype=torch.int32)
    log = (
        x
        if coef is None
        else torch.empty((n, 128), device=x.device, dtype=torch.bfloat16)
    )
    flags = torch.empty(n, device=x.device, dtype=torch.int32) if report else None
    o = _rank_after[(n,)](
        p,
        log,
        w,
        ids,
        flags,
        mode,
        coef is not None,
        num_warps=1,
        enable_fp_fusion=False,
    )
    if report:
        return (
            log,
            w,
            ids,
            dict(
                small=int(flags.sum()),
                reg=o.n_regs,
                spill=o.n_spills,
                shared=o.metadata.shared,
            ),
        )
    return log, w, ids


@triton.jit
def _one_value(X, k):
    g = tl.load(X + k).to(tl.float32)
    u = tl.load(X + k + 384).to(tl.float32)
    return (rounding._silu(g, 1) * u).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _three_act(X, Y, S, PART: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, PART)
    base = X + row * 768 + j
    dst = Y + row * 384 + j
    # No padded fourth stripe, no K split or duplicate scale reductions.
    a = _one_value(base, 0)
    b = _one_value(base, PART)
    c = _one_value(base, 2 * PART)
    peak = tl.maximum(tl.abs(a), tl.maximum(tl.abs(b), tl.abs(c)))
    if PART == 64:
        d = _one_value(base, 192)
        e = _one_value(base, 256)
        f = _one_value(base, 320)
        peak = tl.maximum(peak, tl.maximum(tl.abs(d), tl.maximum(tl.abs(e), tl.abs(f))))
    scale = tl.max(peak, 0) * (1.0 / 127.0)
    tl.store(S + row, scale)
    tl.store(dst, _swiglu_codes(a, scale))
    tl.store(dst + PART, _swiglu_codes(b, scale))
    tl.store(dst + 2 * PART, _swiglu_codes(c, scale))
    if PART == 64:
        tl.store(dst + 192, _swiglu_codes(d, scale))
        tl.store(dst + 256, _swiglu_codes(e, scale))
        tl.store(dst + 320, _swiglu_codes(f, scale))


def act(x, part=128, warps=4, report=False):
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape[-1] == 768
    assert part in (64, 128)
    y = torch.empty((len(x), 384), device=x.device, dtype=torch.int8)
    s = torch.empty(len(x), device=x.device, dtype=torch.float32)
    op = _three_act[(len(x),)](x, y, s, part, num_warps=warps, enable_fp_fusion=False)
    if report:
        return y, s, dict(reg=op.n_regs, spill=op.n_spills, shared=op.metadata.shared)
    return y, s
