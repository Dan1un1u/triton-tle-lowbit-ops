"""Carry Down partials across the two projection phases in a physical slab.

Logical space is always [4096 tokens,8 choices,2048 hidden]. The same
bijection is applied by the store and its eight-input reduction. The first
stage runs independently, then previous-column consumers and next-column
producers share a grid. No swizzling or materialization is done by Python.
"""

import torch
import triton
import triton.language as tl
import seq_joint
import seq_contiguous as cc
from tp_precision import _zip
from tp_float import _unshift


@triton.jit
def _positions(route, col, start, WIDTH: tl.constexpr, KIND: tl.constexpr):
    if KIND == 0:
        return route * 2048 + col
    if KIND == 1 or KIND == 6:
        return ((col // 256) * 32768 + route) * 256 + col % 256
    if KIND == 2 or KIND == 7:
        return (
            (col // 256) * 32768 + (route % 8) * 4096 + route // 8
        ) * 256 + col % 256
    if KIND == 3:
        return ((route % 8) * 4096 + route // 8) * 2048 + col
    if KIND == 4:
        return start * 32768 + route * WIDTH + (col - start)
    if KIND == 5:
        return start * 32768 + ((route % 8) * 4096 + route // 8) * WIDTH + (col - start)
    return (
        (col // 256) * 32768 + (route // 256) * 256 + (route % 8) * 32 + route // 8 % 32
    ) * 256 + col % 256


@triton.jit
def _store(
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
    start,
    WIDTH: tl.constexpr,
    KIND: tl.constexpr,
    M: tl.constexpr,
    MATH: tl.constexpr,
):
    row = tl.minimum(lo, 32768 - M)
    i = row + tl.arange(0, M)
    r = tl.load(R + i)
    ptr = _positions(r, col, start, WIDTH, KIND)
    z = seq_joint._seeded(X, A, B, S, D, e, row, col, M, 256, 64, MATH)
    tl.store(
        T + ptr[:, None] + tl.arange(0, 256)[None, :],
        z,
        ((i >= lo) & (i < hi))[:, None],
    )


@triton.jit
def _one(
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
    j,
    start,
    WIDTH: tl.constexpr,
    KIND: tl.constexpr,
    MATH: tl.constexpr,
):
    tile = j // (WIDTH // 256)
    col = start + (j % (WIDTH // 256)) * 256
    e = tl.load(Lookup + tile, tile < 383, 128)
    if e < 128:
        b = tl.load(Ends + e - 1, e > 0, 0)
        first = tl.load(Tiles + e - 1, e > 0, 0)
        lo = b + (tile - first) * 128
        hi = tl.load(Ends + e)
        if hi - lo <= 64:
            _store(X, A, B, S, D, R, T, e, lo, hi, col, start, WIDTH, KIND, 64, MATH)
        else:
            _store(X, A, B, S, D, R, T, e, lo, hi, col, start, WIDTH, KIND, 128, MATH)


@triton.jit
def _lead(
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
    WIDTH: tl.constexpr,
    KIND: tl.constexpr,
    MATH: tl.constexpr,
):
    _one(
        X, A, B, S, D, R, T, Ends, Tiles, Lookup, tl.program_id(0), 0, WIDTH, KIND, MATH
    )


@triton.jit
def _encode(val, Y, P, loc, emit, G: tl.constexpr):
    av = tl.abs(val.to(tl.float32))
    d = tl.maximum(8, (tl.max(av, 1).to(tl.int32, bitcast=True) >> 23) - 2)
    f = (d << 23).to(tl.float32, bitcast=True)
    sub = av < f[:, None]
    bias = tl.where(sub, f[:, None], 0.0)
    aligned = (av + bias).to(tl.bfloat16)
    raw = aligned.to(tl.uint16, bitcast=True).to(tl.int32)
    exp = (raw >> 7) - d[:, None] + tl.where(sub, 0, 1)
    sign = (val.to(tl.uint16, bitcast=True).to(tl.int32) >> 8) & 128
    lo = sign | (raw & 127)
    p = P.to(tl.pointer_type(tl.uint8))
    j = emit[:, None] * 32 + tl.arange(0, 32)[None, :]
    tl.store(p + j, lo.to(tl.uint8))
    bits = _zip(_zip(exp, G, 32, 2), G, 16, 4)
    k = emit[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(p + 8388608 + k, bits.to(tl.uint8))
    tl.store(p + 10485760 + emit, d.to(tl.uint8))
    v = aligned.to(tl.float32) - bias
    signed = (v.to(tl.int32, bitcast=True) | (sign << 24)).to(tl.float32, bitcast=True)
    tl.store(Y + loc, signed)


@triton.jit
def _consume(
    T, W, P, Y, job, start, WIDTH: tl.constexpr, G: tl.constexpr, KIND: tl.constexpr
):
    steps = job * G + tl.arange(0, G)
    emit = start * 128 + steps
    if KIND >= 6:
        # One stripe per 256 hidden channels, identically ordered across phases.
        token = (steps // 8) % 4096
        col = (emit // 32768) * 256 + steps % 8 * 32
    else:
        token = steps // (WIDTH // 32)
        col = start + steps % (WIDTH // 32) * 32
    c = tl.arange(0, 32)
    loc = (token * 2048 + col)[:, None] + c[None, :]
    acc = tl.full((G, 32), 0.0, tl.float32)
    for i in tl.static_range(8):
        if KIND == 7:
            idx = (emit // 32768) * 8388608 + i * 1048576 + (emit % 32768) * 32
        elif KIND == 5:
            idx = start * 32768 + i * (4096 * WIDTH) + steps * 32
        else:
            idx = _positions(8 * token + i, col, start, WIDTH, KIND)
        z = tl.load(T + idx[:, None] + c[None, :]).to(tl.float32)
        w = tl.load(W + 8 * token + i)
        acc = z * w[:, None] + acc
    _encode(acc.to(tl.bfloat16), Y, P, loc, emit, G)


@triton.jit
def _next(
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
    W,
    P,
    Y,
    WIDTH: tl.constexpr,
    G: tl.constexpr,
    KIND: tl.constexpr,
    MATH: tl.constexpr,
):
    tx: tl.constexpr = WIDTH // G
    mm: tl.constexpr = 3 * ((2048 - WIDTH) // 256)
    pid = tl.program_id(0)
    group = pid // (tx + mm)
    lane = pid % (tx + mm)
    if lane < tx:
        _consume(T, W, P, Y, group * tx + lane, 0, WIDTH, G, KIND)
    else:
        _one(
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
            group * mm + lane - tx,
            WIDTH,
            2048 - WIDTH,
            KIND,
            MATH,
        )


@triton.jit
def _last(T, W, P, Y, WIDTH: tl.constexpr, G: tl.constexpr, KIND: tl.constexpr):
    _consume(T, W, P, Y, tl.program_id(0), WIDTH, 2048 - WIDTH, G, KIND)


@triton.jit
def _unpack_slab(B, Y):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.arange(0, 32)
    idx = row[:, None] * 32 + col[None, :]
    p = B.to(tl.pointer_type(tl.uint8))
    lo = tl.load(p + idx).to(tl.int32)
    bits = tl.load(p + 8388608 + row[:, None] * 8 + tl.arange(0, 8)[None, :]).to(
        tl.int32
    )
    hi = tl.reshape(tl.join(bits & 15, bits >> 4), (32, 16))
    exp = tl.reshape(tl.join(hi & 3, hi >> 2), (32, 32))
    d = tl.load(p + 10485760 + row).to(tl.int32)
    loc = ((row // 8 % 4096) * 64 + (row // 32768) * 8 + row % 8)[:, None] * 32 + col[
        None, :
    ]
    tl.store(Y + loc, _unshift(lo, exp, d))


def logical(t, kind, width):
    if kind == 0:
        return t
    if kind == 3:
        return t.view(8, 4096, 2048).transpose(0, 1).reshape(32768, 2048)
    parts = (width, 2048 - width) if kind in (4, 5) else (256,) * 8
    view = []
    for block, b in zip(t.flatten().split([32768 * i for i in parts]), parts):
        if kind in (2, 5, 7):
            z = block.view(8, 4096, b).transpose(0, 1)
        elif kind == 8:
            z = block.view(128, 8, 32, b).transpose(1, 2)
        else:
            z = block
        view.append(z.reshape(32768, b))
    return torch.cat(view, dim=1)


def run(pair, args, w, spec, info=None, retain=False, math=4, floor=0):
    width, g, drain, kind = spec
    assert width in (1024, 1280, 1536, 1792) and kind in range(9)
    assert g in (32, 64, 128, 256) and drain in (8, 16, 32, 64)
    assert w.numel() == 32768 and w.is_contiguous() and w.dtype == torch.float32
    assert args[-1].numel() == 383 and math in (4, 5, 6, 7)
    if math in (6, 7):
        import seq_precision

        args, w = seq_precision.rescale(args, w, floor)
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    out = torch.empty((8192, 2048), device=args[0].device, dtype=torch.bfloat16)
    t = torch.empty(
        (32768, 2048), device=out.device, dtype=out.dtype if math < 6 else torch.float16
    )
    mat = (*args[:6], t, *args[6:])
    send = (w, peer, out.chunk(2)[pair.rank])
    other = out.chunk(2)[1 - pair.rank]
    opt = dict(num_warps=8, num_stages=2, enable_fp_fusion=False)
    a = _lead[(384 * (width // 256),)](*mat, width, kind, math, **opt)
    b = _next[(128 * (width // g + 3 * ((2048 - width) // 256)),)](
        *mat, *send, width, g, kind, math, **opt
    )
    c = _last[(128 * ((2048 - width) // drain),)](
        t, *send, width, drain, kind, num_warps=4, enable_fp_fusion=False
    )
    pair.fence()
    if kind >= 6:
        d = _unpack_slab[(8192,)](own, other, num_warps=4)
    else:
        d = cc._strip_load[(8192,)](own, other, width, False, num_warps=4)
    if info is not None:
        for name, h in zip(("first", "mix", "last", "read"), (a, b, c, d)):
            info[name] = dict(reg=h.n_regs, spill=h.n_spills, shared=h.metadata.shared)
    return (out, logical(t, kind, width)) if retain else out
