"""Exact ranking with a bounded 32-bit key and an unbounded fallback."""

import torch
import triton
import triton.language as tl
from triton.language.extra.corex import libdevice


@triton.jit
def _select(score, BITONIC: tl.constexpr, SMALL: tl.constexpr, base):
    col = tl.arange(0, 128)
    out = tl.arange(0, 8)
    q = score.to(tl.int32, bitcast=True)
    if SMALL:
        # 25 magnitude bits and seven deterministic tie-break bits.
        # Bias by 2**24 makes the ordering signed-int32 comparable.
        key = (tl.maximum(q - base, 0) - 0x1000000) * 128 + (127 - col)
    else:
        key = q.to(tl.int64) * 128 + (127 - col).to(tl.int64)
    if BITONIC:
        top = tl.topk(key, 8)
        ids = 127 - (top.to(tl.int32) & 127)
        if SMALL:
            vals = ((top >> 7) + 0x1000000 + base).to(tl.float32, bitcast=True)
        else:
            vals = (top >> 7).to(tl.int32).to(tl.float32, bitcast=True)
    else:
        vals = tl.full((8,), 0.0, tl.float32)
        ids = tl.full((8,), 0, tl.int32)
        for j in tl.static_range(8):
            mx = tl.max(key, 0)
            idx = 127 - (mx.to(tl.int32) & 127)
            if SMALL:
                val = ((mx >> 7) + 0x1000000 + base).to(tl.float32, bitcast=True)
                key = tl.where(col == idx, -2147483648, key)
            else:
                val = (mx >> 7).to(tl.int32).to(tl.float32, bitcast=True)
                key = tl.where(col == idx, -1, key)
            ids = tl.where(out == j, idx, ids)
            vals = tl.where(out == j, val, vals)
    return vals, ids


@triton.jit
def _tree(vals):
    # The low-bitonic layout changes the implicit tl.sum tree. Reconstruct
    # ((x0+x4)+(x2+x6)) + ((x1+x5)+(x3+x7)) explicitly.
    a, b = tl.split(tl.reshape(vals, (4, 2)))
    c, d = tl.split(tl.reshape(a, (2, 2)))
    e, f = tl.split(tl.reshape(b, (2, 2)))
    return (tl.sum(c, 0) + tl.sum(d, 0)) + (tl.sum(e, 0) + tl.sum(f, 0))


@triton.jit
def _calc(v, Y, Ids, FLAGS, row, WINDOW: tl.constexpr, BITONIC: tl.constexpr):
    x = libdevice.exp(v - tl.max(v, 0))
    lo, hi = tl.split(tl.reshape(x, (64, 2)))
    a, c = tl.split(tl.reshape(lo, (32, 2)))
    b, d = tl.split(tl.reshape(hi, (32, 2)))
    inv = 1.0 / tl.sum(((a + b) + c) + d, 0)
    score = x * inv
    if WINDOW:
        lower = inv.to(tl.int32, bitcast=True) - 0x1FFFFFF
        # Every score is at most inv. Values outside the window all compare
        # lower than any member. A strict test keeps sentinel keys disjoint.
        valid = tl.sum((score.to(tl.int32, bitcast=True) > lower).to(tl.int32), 0) >= 8
        if valid:
            values, indices = _select(score, BITONIC, True, lower)
        else:
            values, indices = _select(score, False, False, 0)
        if FLAGS is not None:
            tl.store(FLAGS + row, valid.to(tl.int32))
    else:
        values, indices = _select(score, BITONIC, False, 0)
    dst = row * 8 + tl.arange(0, 8)
    if BITONIC:
        den = _tree(values)
    else:
        den = tl.sum(values, 0)
    tl.store(Y + dst, values / den)
    tl.store(Ids + dst, indices)


@triton.jit
def _ordered(X, Y, Ids, FLAGS, WINDOW: tl.constexpr, BITONIC: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    v = tl.load(X + row * 128 + col).to(tl.float32)
    _calc(v, Y, Ids, FLAGS, row, WINDOW, BITONIC)


@triton.jit
def _router_window(X, L, Y, Ids):
    cols = tl.arange(0, 128)
    val = tl.load(X + cols)
    for t in tl.static_range(1, 16):
        val += tl.load(X + t * 128 + cols)
    saved = val.to(tl.bfloat16)
    tl.store(L + cols, saved)
    _calc(saved.to(tl.float32), Y, Ids, None, 0, True, True)


def combined(x, w):
    import router_split as rs

    assert (
        x.shape == (1, 2048)
        and w.shape == (128, 2048)
        and w.is_contiguous()
        and x.is_contiguous()
    )
    assert x.dtype == w.dtype == torch.bfloat16
    partial = rs.partials(x, w)
    logits = torch.empty((1, 128), device=x.device, dtype=x.dtype)
    top = torch.empty((1, 8), device=x.device, dtype=torch.float32)
    ids = torch.empty_like(top, dtype=torch.int32)
    _router_window[(1,)](partial, logits, top, ids, num_warps=1, enable_fp_fusion=False)
    return logits, top, ids


def apply(logits, window, bitonic, *, report=False):
    n = len(logits)
    w = torch.empty((n, 8), device=logits.device, dtype=torch.float32)
    i = torch.empty_like(w, dtype=torch.int32)
    flags = torch.zeros(n, device=w.device, dtype=torch.int32) if report else None
    obj = _ordered[(n,)](
        logits, w, i, flags, window, bitonic, num_warps=1, enable_fp_fusion=False
    )
    if not report:
        return w, i
    return w, i, dict(small=int(flags.sum()), reg=obj.n_regs, spill=obj.n_spills)
