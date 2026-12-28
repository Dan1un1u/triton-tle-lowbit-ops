"""Transpose the INT8 matrix contractions but keep the frozen row-major weights.

Contrast the vector/register layout with exact output checks. No transpose of
input, expert weight or result is materialized in device memory. M and N may
change allocation and spill even for identical arithmetic and CTA dimensions.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate(X, W, S, D, Y, e, part, lo, hi, c, M: tl.constexpr, STYLE: tl.constexpr):
    row = tl.minimum(lo, 32768 - M)
    rr = row + tl.arange(0, M)
    col = c * 128 + tl.arange(0, 128)
    w = W + e * 768 * 2048
    x = tl.make_block_ptr(X, (2048, 32768), (1, 2048), (0, row), (64, M), (0, 1))
    g = tl.make_block_ptr(w, (768, 2048), (2048, 1), (c * 128, 0), (128, 64), (1, 0))
    u = tl.make_block_ptr(
        w, (768, 2048), (2048, 1), (c * 128 + 384, 0), (128, 64), (1, 0)
    )
    ag = tl.full((128, M), 0, tl.int32)
    au = tl.full((128, M), 0, tl.int32)
    sg = tl.load(D + e * 768 + col).to(tl.float32)
    su = tl.load(D + e * 768 + 384 + col).to(tl.float32)
    for k in range(32):
        q = tl.load(x)
        v = tl.load(g)
        t = tl.load(u)
        ag = tl.dot(v, q, ag, out_dtype=tl.int32)
        au = tl.dot(t, q, au, out_dtype=tl.int32)
        x = tl.advance(x, (64, 0))
        g = tl.advance(g, (0, 64))
        u = tl.advance(u, (0, 64))
    s = tl.load(S + rr).to(tl.float32)
    if STYLE == 1:
        gate = (
            (tl.trans(ag).to(tl.float32) * s[:, None] * sg[None, :])
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        up = (
            (tl.trans(au).to(tl.float32) * s[:, None] * su[None, :])
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        silu = tl.where(gate == 0.78515625, 0.5392377376556396, gate * tl.sigmoid(gate))
        tl.store(
            Y + (part * 32768 + rr[:, None]) * 384 + col[None, :],
            (silu * up).to(tl.bfloat16),
            ((rr >= lo) & (rr < hi))[:, None],
        )
    else:
        gate = (
            (ag.to(tl.float32) * s[None, :] * sg[:, None])
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        up = (
            (au.to(tl.float32) * s[None, :] * su[:, None])
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        silu = tl.where(gate == 0.78515625, 0.5392377376556396, gate * tl.sigmoid(gate))
        value = (silu * up).to(tl.bfloat16)
        if STYLE == 2:
            tl.store(
                Y + (part * 32768 + rr[:, None]) * 384 + col[None, :],
                tl.trans(value),
                ((rr >= lo) & (rr < hi))[:, None],
            )
        else:
            tl.store(
                Y + (part * 32768 + rr[None, :]) * 384 + col[:, None],
                value,
                ((rr >= lo) & (rr < hi))[None, :],
            )


@triton.jit
def _swapped_gate(
    X, W0, W1, S, D0, D1, Y, Ends, Blocks, Lookup, BM: tl.constexpr, STYLE: tl.constexpr
):
    p = tl.program_id(0)
    tile = p // 6 // (256 // BM)
    lane = (p // 6) % (256 // BM)
    part = p // 3 % 2
    e = tl.load(Lookup + tile)
    if e < 128:
        before = tl.load(Ends + e - 1, e > 0, 0)
        b = tl.load(Blocks + e - 1, e > 0, 0)
        lo = before + 256 * (tile - b) + lane * BM
        hi = tl.load(Ends + e)
        if part == 0:
            w = W0
            d = D0
        else:
            w = W1
            d = D1
        if lo < hi:
            if BM == 256:
                if hi - lo <= 128:
                    _gate(X, w, S, d, Y, e, part, lo, hi, p % 3, 128, STYLE)
                else:
                    _gate(X, w, S, d, Y, e, part, lo, hi, p % 3, 256, STYLE)
            else:
                _gate(X, w, S, d, Y, e, part, lo, hi, p % 3, 128, STYLE)


@triton.jit
def _transpose_dot(X, W, e, row, col, M: tl.constexpr, N: tl.constexpr):
    w = tl.make_block_ptr(
        W + e * 2048 * 384, (2048, 384), (384, 1), (col, 0), (N, 64), (1, 0)
    )
    x = tl.make_block_ptr(X, (384, 32768), (1, 384), (0, row), (64, M), (0, 1))
    acc = tl.full((N, M), 0, tl.int32)
    for k in range(6):
        a = tl.load(w)
        b = tl.load(x)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        x = tl.advance(x, (64, 0))
        w = tl.advance(w, (0, 64))
    return acc


@triton.jit
def _down(
    X,
    A,
    B,
    S,
    D,
    R,
    T,
    e,
    lo,
    hi,
    col,
    M: tl.constexpr,
    N: tl.constexpr,
    STYLE: tl.constexpr,
):
    row = tl.minimum(lo, 32768 - M)
    ii = row + tl.arange(0, M)
    cc = col + tl.arange(0, N)
    pos = tl.load(R + ii)
    x0 = tl.load(S + ii)
    x1 = tl.load(S + 32768 + ii)
    w = tl.load(D + 2048 * e + cc).to(tl.float32)
    y0 = _transpose_dot(X, A, e, row, col, M, N)
    if STYLE == 1:
        base = tl.trans(y0).to(tl.float32) * x0[:, None]
        y1 = _transpose_dot(X + 32768 * 384, B, e, row, col, M, N)
        v = (base + tl.trans(y1).to(tl.float32) * x1[:, None]) * w[None, :]
        tl.store(
            T + pos[:, None] * 2048 + cc[None, :],
            v.to(tl.bfloat16),
            ((ii >= lo) & (ii < hi))[:, None],
        )
    else:
        base = y0.to(tl.float32) * x0[None, :]
        y1 = _transpose_dot(X + 32768 * 384, B, e, row, col, M, N)
        v = (base + y1.to(tl.float32) * x1[None, :]) * w[:, None]
        if STYLE == 2:
            tl.store(
                T + pos[:, None] * 2048 + cc[None, :],
                tl.trans(v.to(tl.bfloat16)),
                ((ii >= lo) & (ii < hi))[:, None],
            )
        else:
            tl.store(
                T + pos[None, :] * 2048 + cc[:, None],
                v.to(tl.bfloat16),
                ((ii >= lo) & (ii < hi))[None, :],
            )


@triton.jit
def _swapped_down(
    X, A, B, S, D, R, T, Ends, Tiles, Lookup, N: tl.constexpr, STYLE: tl.constexpr
):
    p = tl.program_id(0)
    tile = p // (2048 // N)
    col = p % (2048 // N) * N
    e = tl.load(Lookup + tile)
    if e < 128:
        lo = tl.load(Ends + e - 1, e > 0, 0) + 128 * (
            tile - tl.load(Tiles + e - 1, e > 0, 0)
        )
        hi = tl.load(Ends + e)
        if hi - lo <= 64:
            _down(X, A, B, S, D, R, T, e, lo, hi, col, 64, N, STYLE)
        else:
            _down(X, A, B, S, D, R, T, e, lo, hi, col, 128, N, STYLE)


def run(c, parameters, info=None):
    isgate, style, cols, warps = parameters
    assert style in (1, 2, 3) and cols in (128, 256)
    jit = dict(num_warps=warps, num_stages=2, enable_fp_fusion=False)
    if isgate:
        out = torch.empty_like(c.z)
        kernel = _swapped_gate[(c.gp[-1].numel() * 6 * (256 // cols),)](
            c.x, c.a[0], c.b[0], c.s, c.a[1], c.b[1], out, *c.gp, cols, style, **jit
        )
    else:
        out = torch.empty_like(c.y)
        kernel = _swapped_down[(c.dp[-1].numel() * (2048 // cols),)](
            c.q, c.a[2], c.b[2], c.t, c.a[3], c.ix, out, *c.dp, cols, style, **jit
        )
    if info is not None:
        info.update(
            reg=kernel.n_regs, spill=kernel.n_spills, shared=kernel.metadata.shared
        )
    return out
