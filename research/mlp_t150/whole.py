"""One full-width producer. Share each K tile across six separate column fragments."""

import torch
import triton
import triton.language as tl
from grouped import split
from portable.swiglu import _swiglu_codes


@triton.jit
def _post(a, b, scale, WS, c):
    g = (
        (a.to(tl.float32) * scale[:, None] * tl.load(WS + c).to(tl.float32)[None, :])
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    u = (
        (
            b.to(tl.float32)
            * scale[:, None]
            * tl.load(WS + c + 384).to(tl.float32)[None, :]
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    return (g * tl.sigmoid(g) * u).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _whole_tile(
    X,
    W,
    S,
    WS,
    Y,
    YS,
    expert,
    low,
    high,
    BM: tl.constexpr,
    BK: tl.constexpr,
    PAIRED: tl.constexpr,
):
    first = tl.minimum(low, 65536 - BM)
    rows = first + tl.arange(0, BM)
    valid = (rows >= low) & (rows < high)
    base = W + expert.to(tl.int64) * 768 * 2048
    x = tl.make_block_ptr(X, (65536, 2048), (2048, 1), (first, 0), (BM, BK), (1, 0))
    if PAIRED:
        p = tl.make_block_ptr(base, (2048, 768), (1, 2048), (0, 0), (BK, 256), (0, 1))
        q = tl.make_block_ptr(base, (2048, 768), (1, 2048), (0, 256), (BK, 256), (0, 1))
        t = tl.make_block_ptr(base, (2048, 768), (1, 2048), (0, 512), (BK, 256), (0, 1))
        a = tl.full((BM, 256), 0, tl.int32)
        b = tl.full((BM, 256), 0, tl.int32)
        c = tl.full((BM, 256), 0, tl.int32)
        for _ in range(2048 // BK):
            y = tl.load(x)
            a = tl.dot(y, tl.load(p), a, out_dtype=tl.int32)
            b = tl.dot(y, tl.load(q), b, out_dtype=tl.int32)
            c = tl.dot(y, tl.load(t), c, out_dtype=tl.int32)
            x = tl.advance(x, (0, BK))
            p = tl.advance(p, (BK, 0))
            q = tl.advance(q, (BK, 0))
            t = tl.advance(t, (BK, 0))
        a0, b0 = tl.split(tl.reshape(a, (BM, 128, 2)))
        a1, b1 = tl.split(tl.reshape(b, (BM, 128, 2)))
        a2, b2 = tl.split(tl.reshape(c, (BM, 128, 2)))
    else:
        g0 = tl.make_block_ptr(base, (2048, 768), (1, 2048), (0, 0), (BK, 128), (0, 1))
        g1 = tl.make_block_ptr(
            base, (2048, 768), (1, 2048), (0, 128), (BK, 128), (0, 1)
        )
        g2 = tl.make_block_ptr(
            base, (2048, 768), (1, 2048), (0, 256), (BK, 128), (0, 1)
        )
        u0 = tl.make_block_ptr(
            base, (2048, 768), (1, 2048), (0, 384), (BK, 128), (0, 1)
        )
        u1 = tl.make_block_ptr(
            base, (2048, 768), (1, 2048), (0, 512), (BK, 128), (0, 1)
        )
        u2 = tl.make_block_ptr(
            base, (2048, 768), (1, 2048), (0, 640), (BK, 128), (0, 1)
        )
        a0 = tl.full((BM, 128), 0, tl.int32)
        a1 = tl.full((BM, 128), 0, tl.int32)
        a2 = tl.full((BM, 128), 0, tl.int32)
        b0 = tl.full((BM, 128), 0, tl.int32)
        b1 = tl.full((BM, 128), 0, tl.int32)
        b2 = tl.full((BM, 128), 0, tl.int32)
        for _ in range(2048 // BK):
            y = tl.load(x)
            a0 = tl.dot(y, tl.load(g0), a0, out_dtype=tl.int32)
            a1 = tl.dot(y, tl.load(g1), a1, out_dtype=tl.int32)
            a2 = tl.dot(y, tl.load(g2), a2, out_dtype=tl.int32)
            b0 = tl.dot(y, tl.load(u0), b0, out_dtype=tl.int32)
            b1 = tl.dot(y, tl.load(u1), b1, out_dtype=tl.int32)
            b2 = tl.dot(y, tl.load(u2), b2, out_dtype=tl.int32)
            x = tl.advance(x, (0, BK))
            g0 = tl.advance(g0, (BK, 0))
            g1 = tl.advance(g1, (BK, 0))
            g2 = tl.advance(g2, (BK, 0))
            u0 = tl.advance(u0, (BK, 0))
            u1 = tl.advance(u1, (BK, 0))
            u2 = tl.advance(u2, (BK, 0))
    s = tl.load(S + rows)
    n = tl.arange(0, 128)
    ch = expert * 768 + n
    h0 = _post(a0, b0, s, WS, ch)
    h1 = _post(a1, b1, s, WS, ch + 128)
    h2 = _post(a2, b2, s, WS, ch + 256)
    peak = tl.max(tl.maximum(tl.abs(h0), tl.maximum(tl.abs(h1), tl.abs(h2))), 1)
    scale = peak * (1.0 / 127.0)
    dest = Y + rows[:, None] * 384 + n[None, :]
    tl.store(dest, _swiglu_codes(h0, scale[:, None]), valid[:, None])
    tl.store(dest + 128, _swiglu_codes(h1, scale[:, None]), valid[:, None])
    tl.store(dest + 256, _swiglu_codes(h2, scale[:, None]), valid[:, None])
    tl.store(YS + rows, scale, valid)


@triton.jit
def _whole(
    X,
    W,
    S,
    WS,
    Y,
    YS,
    Ends,
    Tiles,
    Owners,
    M: tl.constexpr,
    K: tl.constexpr,
    PAIR: tl.constexpr,
):
    block = tl.program_id(0)
    expert = tl.load(Owners + block)
    if expert < 128:
        left = tl.load(Ends + expert - 1, expert > 0, 0)
        right = tl.load(Ends + expert)
        first = tl.load(Tiles + expert - 1, expert > 0, 0)
        low = left + (block - first) * M
        _whole_tile(X, W, S, WS, Y, YS, expert, low, right, M, K, PAIR)


def launch(c, w, bm, bk, warps, stages, pack, res):
    md = split(c.counts, bm)
    q = torch.empty_like(c.q)
    s = torch.empty_like(c.s)
    fn = _whole[(md[-1].numel(),)](
        c.ec,
        w,
        c.es,
        c.w13_weight_scale,
        q,
        s,
        *md,
        bm,
        bk,
        pack,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    res.update(regs=fn.n_regs, spills=fn.n_spills, shared=fn.metadata.shared)
    return q, s
