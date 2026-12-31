"""Joint K-partition Down projection. Evaluate the cost of preserving two scales.

Mode 4 is delayed restoration. Mode 5 rounds each partial back to BF16.
Modes 6/7 use protected FP16 staging with delayed/early restoration.
The FP16 modes require the rescaled inputs from seq_precision and are opt-in.
"""

import torch
import triton
import triton.language as tl
import mlp_kernels as mk
import seq_down as sd


@triton.jit
def _joint_scale(G, Y, YS, R: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    p = G.to(tl.pointer_type(tl.uint32))
    off = row[:, None] * 192 + tl.arange(0, 64)[None, :]
    a0, b0 = mk._two_bf16(p + off)
    c0, d0 = mk._two_bf16(p + off + 64)
    e0, f0 = mk._two_bf16(p + off + 128)
    a1, b1 = mk._two_bf16(p + off + 32768 * 192)
    c1, d1 = mk._two_bf16(p + off + 32768 * 192 + 64)
    e1, f1 = mk._two_bf16(p + off + 32768 * 192 + 128)
    v0 = tl.maximum(
        tl.maximum(tl.abs(a0), tl.abs(b0)), tl.maximum(tl.abs(c0), tl.abs(d0))
    )
    v1 = tl.maximum(
        tl.maximum(tl.abs(a1), tl.abs(b1)), tl.maximum(tl.abs(c1), tl.abs(d1))
    )
    v2 = tl.maximum(
        tl.maximum(tl.abs(e0), tl.abs(f0)), tl.maximum(tl.abs(e1), tl.abs(f1))
    )
    s = tl.max(tl.maximum(v0, tl.maximum(v1, v2)), 1) * (1.0 / 127.0)
    q = Y.to(tl.pointer_type(tl.uint16)) + off
    mk._swiglu_store_pair(q, a0, b0, s[:, None])
    mk._swiglu_store_pair(q + 64, c0, d0, s[:, None])
    mk._swiglu_store_pair(q + 128, e0, f0, s[:, None])
    mk._swiglu_store_pair(q + 32768 * 192, a1, b1, s[:, None])
    mk._swiglu_store_pair(q + 32768 * 192 + 64, c1, d1, s[:, None])
    mk._swiglu_store_pair(q + 32768 * 192 + 128, e1, f1, s[:, None])
    tl.store(YS + row, s)


@triton.jit
def _pair(
    X,
    A,
    B,
    S,
    D,
    e,
    row,
    col,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    MODE: tl.constexpr,
):
    x0 = tl.make_block_ptr(X, (32768, 384), (384, 1), (row, 0), (M, K), (1, 0))
    x1 = tl.make_block_ptr(
        X + 32768 * 384, (32768, 384), (384, 1), (row, 0), (M, K), (1, 0)
    )
    w0 = tl.make_block_ptr(
        A + e * 2048 * 384, (384, 2048), (1, 384), (0, col), (K, N), (0, 1)
    )
    w1 = tl.make_block_ptr(
        B + e * 2048 * 384, (384, 2048), (1, 384), (0, col), (K, N), (0, 1)
    )
    s0 = tl.load(S + row + tl.arange(0, M)).to(tl.float32)
    v = tl.load(D + e * 2048 + col + tl.arange(0, N)).to(tl.float32)
    if MODE != 1:
        s1 = tl.load(S + 32768 + row + tl.arange(0, M)).to(tl.float32)
    y0 = tl.zeros((M, N), tl.int32)
    y1 = tl.zeros((M, N), tl.int32)
    for i in range(384 // K):
        a0 = tl.load(x0)
        b0 = tl.load(w0)
        a1 = tl.load(x1)
        b1 = tl.load(w1)
        y0 = tl.dot(a0, b0, y0, out_dtype=tl.int32)
        if MODE == 1:
            y0 = tl.dot(a1, b1, y0, out_dtype=tl.int32)
        else:
            y1 = tl.dot(a1, b1, y1, out_dtype=tl.int32)
        x0 = tl.advance(x0, (0, K))
        w0 = tl.advance(w0, (K, 0))
        x1 = tl.advance(x1, (0, K))
        w1 = tl.advance(w1, (K, 0))
    u = y0.to(tl.float32) * s0[:, None]
    if MODE == 1:
        return (u * v[None, :]).to(tl.bfloat16)
    else:
        t = y1.to(tl.float32) * s1[:, None]
        if MODE == 2:
            return ((u + t) * v[None, :]).to(tl.bfloat16)
        else:
            p = (u * v[None, :]).to(tl.bfloat16).to(tl.float32)
            q = (t * v[None, :]).to(tl.bfloat16).to(tl.float32)
            return (p + q).to(tl.bfloat16)


@triton.jit
def _seeded(
    X,
    A,
    B,
    S,
    D,
    e,
    row,
    col,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    MODE: tl.constexpr,
):
    # Mode 3 only: the caller must check max(s0/s1) <= 256 on nonzero
    # rows. The absolute integer result is then <= 257*384*127*128 < 2**31.
    x0 = tl.make_block_ptr(X, (32768, 384), (384, 1), (row, 0), (M, K), (1, 0))
    x1 = tl.make_block_ptr(
        X + 32768 * 384, (32768, 384), (384, 1), (row, 0), (M, K), (1, 0)
    )
    w0 = tl.make_block_ptr(
        A + e * 2048 * 384, (384, 2048), (1, 384), (0, col), (K, N), (0, 1)
    )
    w1 = tl.make_block_ptr(
        B + e * 2048 * 384, (384, 2048), (1, 384), (0, col), (K, N), (0, 1)
    )
    s0 = tl.load(S + row + tl.arange(0, M)).to(tl.float32)
    t = tl.load(S + 32768 + row + tl.arange(0, M)).to(tl.float32)
    if MODE == 3:
        s1 = tl.where(t > 0, t, s0)
    else:
        s1 = t
    v = tl.load(D + e * 2048 + col + tl.arange(0, N)).to(tl.float32)
    y0 = tl.zeros((M, N), tl.int32)
    for i in range(384 // K):
        a0 = tl.load(x0)
        b0 = tl.load(w0)
        y0 = tl.dot(a0, b0, y0, out_dtype=tl.int32)
        x0 = tl.advance(x0, (0, K))
        w0 = tl.advance(w0, (K, 0))
    if MODE == 3:
        ratio = s0 / tl.where(s1 > 0, s1, 1.0)
        y1 = (y0.to(tl.float32) * ratio[:, None]).to(tl.int32)
    else:
        f = y0.to(tl.float32) * s0[:, None]
        if MODE == 5 or MODE == 7:
            f = (f * v[None, :]).to(tl.bfloat16).to(tl.float32)
        y1 = tl.zeros((M, N), tl.int32)
    for i in range(384 // K):
        a1 = tl.load(x1)
        b1 = tl.load(w1)
        y1 = tl.dot(a1, b1, y1, out_dtype=tl.int32)
        x1 = tl.advance(x1, (0, K))
        w1 = tl.advance(w1, (K, 0))
    if MODE == 3:
        return (y1.to(tl.float32) * s1[:, None] * v[None, :]).to(tl.bfloat16)
    else:
        if MODE == 5 or MODE == 7:
            g = (y1.to(tl.float32) * s1[:, None] * v[None, :]).to(tl.bfloat16)
            if MODE == 7:
                return (f + g.to(tl.float32)).to(tl.float16)
            else:
                return (f + g.to(tl.float32)).to(tl.bfloat16)
        else:
            merged = (f + y1.to(tl.float32) * s1[:, None]) * v[None, :]
            if MODE == 6:
                return merged.to(tl.float16)
            else:
                return merged.to(tl.bfloat16)


@triton.jit
def _tile(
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
    MODE: tl.constexpr,
):
    row = tl.minimum(lo, 32768 - M)
    i = row + tl.arange(0, M)
    v = tl.load(R + i)
    if MODE >= 3:
        z = _seeded(X, A, B, S, D, e, row, col, M, N, K, MODE)
    else:
        z = _pair(X, A, B, S, D, e, row, col, M, N, K, MODE)
    tl.store(
        T + v[:, None] * 2048 + col + tl.arange(0, N)[None, :],
        z,
        ((i >= lo) & (i < hi))[:, None],
    )


@triton.jit
def _joint_down(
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
    MODE: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // (2048 // N)
    col = pid % (2048 // N) * N
    e = tl.load(Lookup + tile)
    if e < 128:
        base = tl.load(Ends + e - 1, e > 0, 0)
        off = tl.load(Tiles + e - 1, e > 0, 0)
        lo = base + (tile - off) * M
        hi = tl.load(Ends + e)
        if hi - lo <= M // 2:
            _tile(X, A, B, S, D, R, T, e, lo, hi, col, M // 2, N, K, MODE)
        else:
            _tile(X, A, B, S, D, R, T, e, lo, hi, col, M, N, K, MODE)


def quant(c, merge):
    x = torch.empty_like(c.q)
    s = torch.empty_like(c.t) if not merge else torch.empty_like(c.t[:32768])
    if merge:
        _joint_scale[(32768,)](c.z, x, s, 1, num_warps=1, enable_fp_fusion=False)
    else:
        mk._finish_packed[(32768,)](c.z, x, s, 2, num_warps=2, enable_fp_fusion=False)
    return x, s


def launch(c, qs, spec, info=None):
    m, n, k, w, st, mode = spec
    x, s = qs
    assert s.numel() == (32768 if mode == 1 else 65536)
    out = torch.empty_like(c.y)
    plan = c.gp if m == 256 else c.dp
    grid = (plan[-1].numel() * (2048 // n),)
    if mode < 0:
        op = sd._pair_down[grid](
            x,
            c.a[2],
            s,
            c.a[3],
            c.b[2],
            c.b[3],
            c.ix,
            out,
            *plan,
            m,
            n,
            True,
            num_warps=w,
            num_stages=st,
            enable_fp_fusion=False,
        )
    else:
        assert (
            k == 64
            and m in [128, 256]
            and 128 * 1024 >= (m + n) * k * (1 if mode >= 3 else 2) * st
        )
        op = _joint_down[grid](
            x,
            c.a[2],
            c.b[2],
            s,
            c.a[3],
            c.ix,
            out,
            *plan,
            m,
            n,
            k,
            mode,
            num_warps=w,
            num_stages=st,
            enable_fp_fusion=False,
        )
    if info is not None:
        info.update(reg=op.n_regs, shared=op.metadata.shared, spill=op.n_spills)
    return out
