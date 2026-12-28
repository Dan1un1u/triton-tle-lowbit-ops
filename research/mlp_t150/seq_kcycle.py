"""Tune the K loop without crossing a dynamic row-scale boundary.

Only the matrix implementation changes. Every accepted variant must return
all BF16 values in route order, including tail routes, with identical bits.
"""

import torch
import triton
import triton.language as tl
import seq_joint as sj


@triton.jit
def _dot6(
    X,
    W,
    e,
    row,
    col,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    U: tl.constexpr,
):
    x = tl.make_block_ptr(X, (32768, 384), (384, 1), (row, 0), (M, K), (1, 0))
    w = tl.make_block_ptr(
        W + e * 2048 * 384, (384, 2048), (1, 384), (0, col), (K, N), (0, 1)
    )
    y = tl.full((M, N), 0, tl.int32)
    if U == 1:
        for i in tl.static_range(384 // K):
            a = tl.load(x)
            b = tl.load(w)
            y = tl.dot(a, b, y, out_dtype=tl.int32)
            x = tl.advance(x, (0, K))
            w = tl.advance(w, (K, 0))
    elif U == 2:
        for i in range(384 // (K * 2)):
            a = tl.load(x)
            b = tl.load(w)
            a1 = tl.load(tl.advance(x, (0, K)))
            b1 = tl.load(tl.advance(w, (K, 0)))
            y = tl.dot(a, b, y, out_dtype=tl.int32)
            y = tl.dot(a1, b1, y, out_dtype=tl.int32)
            x = tl.advance(x, (0, 2 * K))
            w = tl.advance(w, (2 * K, 0))
    else:
        for i in range(384 // K):
            a = tl.load(x)
            b = tl.load(w)
            y = tl.dot(a, b, y, out_dtype=tl.int32)
            x = tl.advance(x, (0, K))
            w = tl.advance(w, (K, 0))
    return y


@triton.jit
def _block(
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
    K: tl.constexpr,
    U: tl.constexpr,
):
    if U == 0:
        sj._tile(X, A, B, S, D, R, T, e, lo, hi, col, M, N, K, 4)
    else:
        row = tl.minimum(lo, 32768 - M)
        i = row + tl.arange(0, M)
        sc0 = tl.load(S + i)
        sc1 = tl.load(S + 32768 + i)
        u = _dot6(X, A, e, row, col, M, N, K, U)
        f = u.to(tl.float32) * sc0[:, None]
        v = _dot6(X + 32768 * 384, B, e, row, col, M, N, K, U)
        w = tl.load(D + e * 2048 + col + tl.arange(0, N)).to(tl.float32)
        z = ((f + v.to(tl.float32) * sc1[:, None]) * w[None, :]).to(tl.bfloat16)
        r = tl.load(R + i)
        tl.store(
            T + r[:, None] * 2048 + col + tl.arange(0, N)[None, :],
            z,
            ((i >= lo) & (i < hi))[:, None],
        )


@triton.jit
def _loop(
    X,
    A,
    B,
    S,
    D,
    R,
    T,
    Ends,
    Tiles,
    Lookup,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    U: tl.constexpr,
    FULL: tl.constexpr,
):
    p = tl.program_id(0)
    tile = p // (2048 // N) // (128 // M)
    lane = (p // (2048 // N)) % (128 // M)
    col = (p % (2048 // N)) * N
    e = tl.load(Lookup + tile)
    if e < 128:
        base = tl.load(Ends + e - 1, e > 0, 0)
        offset = tl.load(Tiles + e - 1, e > 0, 0)
        lo = base + 128 * (tile - offset) + lane * M
        hi = tl.load(Ends + e)
        if FULL:
            if lo < hi:
                _block(X, A, B, S, D, R, T, e, lo, hi, col, M, N, K, U)
        else:
            if hi - lo <= 64:
                _block(X, A, B, S, D, R, T, e, lo, hi, col, 64, N, K, U)
            else:
                _block(X, A, B, S, D, R, T, e, lo, hi, col, M, N, K, U)


def run(c, config, info=None):
    m, n, k, w, st, u, full = config
    assert m in [64, 128] and n in [128, 256, 512] and k in (32, 64, 128)
    assert (m == 128 or full == 1) and (u != 2 or 384 % (2 * k) == 0)
    y = torch.empty_like(c.y)
    grid = (c.dp[-1].numel() * (2048 // n) * (128 // m),)
    h = _loop[grid](
        c.q,
        c.a[2],
        c.b[2],
        c.t,
        c.a[3],
        c.ix,
        y,
        *c.dp,
        m,
        n,
        k,
        u,
        full,
        num_warps=w,
        num_stages=st,
        enable_fp_fusion=False,
    )
    if info is not None:
        info.update(reg=h.n_regs, smem=h.metadata.shared, spill=h.n_spills)
    return y
