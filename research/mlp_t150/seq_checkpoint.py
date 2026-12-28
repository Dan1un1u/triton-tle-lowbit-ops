"""Retain the INT32 subtotal at K=384 rather than draining the pipeline.

For full = A+B, snapshot = A, B is recovered by an exact subtraction. For the
actual 768 INT8 pairs the magnitude is bounded by 768*128*128 = 12,582,912.
This includes synthetic -128 and is also below 2**24. Never add the two row
scales. Packing [G0,G1] changes the K stride, not the calibration contract.
"""

import torch
import triton
import triton.language as tl
from mlp_kernels import _two_bf16, _swiglu_store_pair


@triton.jit
def _direct384(G, Y, S, BM: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.arange(0, 64)
    i = r[:, None] * 192 + n[None, :]
    p = G.to(tl.pointer_type(tl.uint32)) + i
    a, b = _two_bf16(p)
    c, d = _two_bf16(p + 64)
    e, f = _two_bf16(p + 128)
    v0 = tl.maximum(tl.abs(a), tl.abs(b))
    v1 = tl.maximum(tl.abs(c), tl.abs(d))
    v2 = tl.maximum(tl.abs(e), tl.abs(f))
    s = tl.max(tl.maximum(v0, tl.maximum(v1, v2)), 1) * (1.0 / 127.0)
    # Each input partition writes its own 384 bytes, in one pass.
    dr = (r % 32768) * 384 + (r // 32768) * 192
    dest = Y.to(tl.pointer_type(tl.uint16)) + dr[:, None] + n[None, :]
    _swiglu_store_pair(dest, a, b, s[:, None])
    _swiglu_store_pair(dest + 64, c, d, s[:, None])
    _swiglu_store_pair(dest + 128, e, f, s[:, None])
    tl.store(S + r[:, None] + n[None, :], s[:, None], n[None, :] == 0)


@triton.jit
def _continuous(
    X,
    A,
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
    MODE: tl.constexpr,
):
    row = tl.minimum(lo, 32768 - M)
    i = row + tl.arange(0, M)
    x = tl.make_block_ptr(X, (32768, 768), (768, 1), (row, 0), (M, 64), (1, 0))
    w = tl.make_block_ptr(
        A + e * 2048 * 768, (768, 2048), (1, 768), (0, col), (64, N), (0, 1)
    )
    s0 = tl.load(S + i)
    s1 = tl.load(S + 32768 + i)
    d = tl.load(D + e * 2048 + col + tl.arange(0, N)).to(tl.float32)
    rid = tl.load(R + i)
    acc = tl.full((M, N), 0, tl.int32)
    saved = tl.full((M, N), 0, tl.int32)
    if MODE == 0:
        for k in range(6):
            acc = tl.dot(tl.load(x), tl.load(w), acc, out_dtype=tl.int32)
            x = tl.advance(x, (0, 64))
            w = tl.advance(w, (64, 0))
        saved = acc
        acc = tl.full((M, N), 0, tl.int32)
        for k in range(6):
            acc = tl.dot(tl.load(x), tl.load(w), acc, out_dtype=tl.int32)
            x = tl.advance(x, (0, 64))
            w = tl.advance(w, (64, 0))
    else:
        for k in range(12):
            acc = tl.dot(tl.load(x), tl.load(w), acc, out_dtype=tl.int32)
            x = tl.advance(x, (0, 64))
            w = tl.advance(w, (64, 0))
            if MODE == 1 or MODE == 2:
                if k == 5:
                    saved = acc
                    if MODE == 2:
                        acc = tl.full((M, N), 0, tl.int32)
            elif MODE == 3 or MODE == 4:
                saved = tl.where(k == 5, acc, saved)
                if MODE == 4:
                    acc = tl.where(k == 5, 0, acc)
        if MODE == 1 or MODE == 3:
            acc = acc - saved
    z = (saved.to(tl.float32) * s0[:, None] + acc.to(tl.float32) * s1[:, None]) * d[
        None, :
    ]
    out = T + rid[:, None] * 2048 + col + tl.arange(0, N)[None, :]
    tl.store(out, z.to(tl.bfloat16), ((i >= lo) & (i < hi))[:, None])


@triton.jit
def _run(
    X,
    A,
    S,
    D,
    R,
    T,
    Ends,
    Tiles,
    Lookup,
    N: tl.constexpr,
    MODE: tl.constexpr,
    FULL: tl.constexpr,
):
    p = tl.program_id(0)
    tile = p // (2048 // N)
    col = p % (2048 // N) * N
    e = tl.load(Lookup + tile)
    if e < 128:
        base = tl.load(Ends + e - 1, e > 0, 0)
        off = tl.load(Tiles + e - 1, e > 0, 0)
        lo = base + 128 * (tile - off)
        hi = tl.load(Ends + e)
        if FULL:
            _continuous(X, A, S, D, R, T, e, lo, hi, col, 128, N, MODE)
        else:
            if hi - lo <= 64:
                _continuous(X, A, S, D, R, T, e, lo, hi, col, 64, N, MODE)
            else:
                _continuous(X, A, S, D, R, T, e, lo, hi, col, 128, N, MODE)


def quant(c):
    q = torch.empty((32768, 768), device=c.q.device, dtype=c.q.dtype)
    s = torch.empty_like(c.t)
    _direct384[(32768,)](c.z, q, s, 2, num_warps=2, enable_fp_fusion=False)
    return q, s


def run(c, packed, cfg, qs=None, info=None):
    mode, n, warps, stages, full = cfg
    assert n in (128, 256) and mode in (0, 1, 2, 3, 4) and full in (1, 0)
    q, t = quant(c) if qs is None else qs
    y = torch.empty_like(c.y)
    fn = _run[(383 * (2048 // n),)](
        q,
        packed,
        t,
        c.a[3],
        c.ix,
        y,
        *c.dp,
        n,
        mode,
        full,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    if info is not None:
        info.update(reg=fn.n_regs, spill=fn.n_spills, shared=fn.metadata.shared)
    return y
