"""Local Down reduction for a half-token dispatch. Two independent INT8 scales per route."""

import torch
import triton
import triton.language as tl
import tp_codec as tc
import tp_float as fp
from tp_precision import _zip, _unzip
import seq_shard as seq


@triton.jit
def _partial(X, W, S, SW, start, e, col, M: tl.constexpr, N: tl.constexpr):
    x = tl.make_block_ptr(X, (32768, 384), (384, 1), (start, 0), (M, 64), (1, 0))
    w = tl.make_block_ptr(
        W + e * 2048 * 384, (384, 2048), (1, 384), (0, col), (64, N), (0, 1)
    )
    a = tl.zeros((M, N), tl.int32)
    ws = tl.load(SW + e * 2048 + col + tl.arange(0, N)).to(tl.float32)
    xs = tl.load(S + start + tl.arange(0, M)).to(tl.float32)
    for k in range(6):
        h = tl.load(x)
        t = tl.load(w)
        a = tl.dot(h, t, a, out_dtype=tl.int32)
        x = tl.advance(x, (0, 64))
        w = tl.advance(w, (64, 0))
    return (a.to(tl.float32) * xs[:, None] * ws[None, :]).to(tl.bfloat16)


@triton.jit
def _tile(
    X,
    W,
    S,
    SW,
    W1,
    SW1,
    R,
    Out,
    e,
    lo,
    hi,
    col,
    M: tl.constexpr,
    N: tl.constexpr,
    PRE: tl.constexpr,
):
    start = tl.minimum(lo, 32768 - M)
    r = start + tl.arange(0, M)
    idx = tl.load(R + r)
    a = _partial(X, W, S, SW, start, e, col, M, N)
    b = _partial(X + 32768 * 384, W1, S + 32768, SW1, start, e, col, M, N)
    y = a.to(tl.float32) + b.to(tl.float32)
    if PRE:
        y = y.to(tl.bfloat16)
    dest = Out + idx[:, None] * 2048 + (col + tl.arange(0, N)[None, :])
    tl.store(dest, y, ((r >= lo) & (r < hi))[:, None])


@triton.jit
def _pair_down(
    X,
    W,
    S,
    SW,
    W1,
    SW1,
    R,
    Out,
    Ends,
    Tiles,
    Lookup,
    M: tl.constexpr,
    N: tl.constexpr,
    PRE: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // (2048 // N)
    col = (pid % (2048 // N)) * N
    e = tl.load(Lookup + tile)
    if e < 128:
        left = tl.load(Ends + e - 1, e > 0, 0)
        offset = tl.load(Tiles + e - 1, e > 0, 0)
        lo = left + (tile - offset) * M
        hi = tl.load(Ends + e)
        if hi - lo <= M // 2:
            _tile(X, W, S, SW, W1, SW1, R, Out, e, lo, hi, col, M // 2, N, PRE)
        else:
            _tile(X, W, S, SW, W1, SW1, R, Out, e, lo, hi, col, M, N, PRE)


def down(c, q, s, m=256, n=256, w=16, st=2, pre=True, res=None):
    assert c.w2_weight.shape[0] == 256 and c.plan[-1].numel() == 65536 // m + 127
    y = torch.empty(
        (32768, 2048), device=q.device, dtype=torch.bfloat16 if pre else torch.float32
    )
    k = _pair_down[(c.plan[-1].numel() * (2048 // n),)](
        q,
        c.w2_weight,
        s,
        c.w2_weight_scale,
        c.w2_weight[128:],
        c.w2_weight_scale[128:],
        c.routes,
        y,
        *c.plan,
        m,
        n,
        pre,
        num_warps=w,
        num_stages=st,
        enable_fp_fusion=False,
    )
    if res is not None:
        res.update(regs=k.n_regs, spills=k.n_spills, smem=k.metadata.shared)
    return y


@triton.jit
def _pair_reduce(
    X,
    W,
    T,
    R: tl.constexpr,
    G: tl.constexpr,
    TOGETHER: tl.constexpr,
    PACK: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * G + tl.arange(0, G)[None, :]
    x = tc._local(X, W, i, R, G, True)
    if not TOGETHER:
        x1 = tc._local(X + 32768 * 2048, W, i, R, G, True)
        x = (x1.to(tl.float32) + x.to(tl.float32)).to(tl.bfloat16)
    if PACK:
        a = tl.abs(x.to(tl.float32))
        d = tl.maximum(8, (tl.max(a, 1).to(tl.int32, bitcast=True) >> 23) - 2)
        bias = (d << 23).to(tl.float32, bitcast=True)
        small = a < bias[:, None]
        aligned = (a + tl.where(small, bias[:, None], 0.0)).to(tl.bfloat16)
        bits = aligned.to(tl.uint16, bitcast=True).to(tl.int32)
        code_exp = (bits >> 7) - d[:, None] + tl.where(small, 0, 1)
        sign = (x.to(tl.uint16, bitcast=True) >> 8) & 128
        tl.store(T + i, (sign.to(tl.int32) | (bits & 127)).to(tl.uint8))
        tl.store(T + 10485760 + row, d.to(tl.uint8))
        pair = _zip(code_exp, R, G, 2)
        high = _zip(pair, R, G // 2, 4)
        j = row[:, None] * (G // 4) + tl.arange(0, G // 4)[None, :]
        tl.store(T + 8388608 + j, high.to(tl.uint8))
    else:
        tl.store(T + i, x)


@triton.jit
def _inflate(X, Y, R: tl.constexpr, G: tl.constexpr):
    pid = tl.program_id(0)
    half = pid // (8388608 // (G * R))
    row = (pid % (8388608 // (G * R))) * R + tl.arange(0, R)
    p = X + half * (10485760 + 8388608 // G)
    i = row[:, None] * G + tl.arange(0, G)[None, :]
    lo = tl.load(p + i).to(tl.int32)
    j = row[:, None] * (G // 4) + tl.arange(0, G // 4)[None, :]
    u = tl.load(p + 8388608 + j).to(tl.int32)
    e = _unzip(_unzip(u, R, G // 2, 4), R, G, 2)
    d = tl.load(p + 10485760 + row).to(tl.int32)
    tl.store(Y + half * 8388608 + i, fp._unshift(lo, e, d))


def combine(y, w, pack=True, g=32, b=512, warps=4, group=None):
    together = y.shape[0] == 32768
    assert y.is_contiguous() and w.is_contiguous() and w.numel() == 32768
    assert y.shape in ((32768, 2048), (65536, 2048)) and y.dtype in (
        torch.bfloat16,
        torch.float32,
    )
    if pack:
        t = torch.empty((10485760 + 8388608 // g,), device=y.device, dtype=torch.uint8)
    else:
        t = torch.empty((4096, 2048), device=y.device, dtype=torch.bfloat16)
    _pair_reduce[(8388608 // b,)](
        y, w, t, b // g, g, together, pack, num_warps=warps, enable_fp_fusion=False
    )
    z = seq.gather(t, group)
    if not pack:
        return z
    a = torch.empty((8192, 2048), device=y.device, dtype=torch.bfloat16)
    _inflate[(16777216 // 1024,)](z, a, 1024 // g, g, num_warps=4)
    return a
