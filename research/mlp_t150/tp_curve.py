"""Opt-in eight-bit channel exchange with two grid spacings and a BF16 maximum.

Coding is only on each TP partial after the eight experts have contributed.
No checkpoint changes. The break C is in code units. The unsigned coordinate
for code j is j + (ratio-1)*max(0,j-C). A constant ratio of one is INT8.
"""

import torch
import triton
import triton.language as tl
from tp_concurrent import _column, _tp_first, _remap


@triton.jit
def _curve_expand(q, high, C: tl.constexpr, RATIO: tl.constexpr):
    length: tl.constexpr = C + (127 - C) * RATIO
    a = tl.abs(q)
    z = a + tl.maximum(0, a - C) * (RATIO - 1)
    y = (z.to(tl.float32) * high[:, None]) * (1.0 / length)
    return tl.where(q < 0, -y, y).to(tl.bfloat16)


@triton.jit
def _curve_code(x, high, C: tl.constexpr, RATIO: tl.constexpr):
    length: tl.constexpr = C + (127 - C) * RATIO
    v = tl.abs(x.to(tl.float32)) * length
    z = v / tl.where(high == 0, 1.0, high)[:, None]
    if RATIO > 1:
        z = tl.minimum(z, (z + (RATIO - 1) * C) * (1.0 / RATIO))
    base = z.to(tl.int32)
    # Explicit half-way comparison after rescaling: only the integer floor
    # uses division. The two sides of the test are exactly representable
    # for the finite BF16 partials observed here.
    step = tl.where(base < C, 1, RATIO)
    k = base + tl.maximum(0, base - C) * (RATIO - 1)
    cut = (k * 2 + step).to(tl.float32) * high[:, None]
    twice = v * 2.0
    up = (twice > cut) | ((twice == cut) & ((base & 1) != 0))
    code = tl.minimum(127, base + up.to(tl.int32))
    return tl.where(x < 0, -code, code)


@triton.jit
def _curve_put(
    T,
    W,
    P,
    Y,
    job,
    start,
    WIDTH: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    C: tl.constexpr,
    RATIO: tl.constexpr,
):
    rows = job * G + tl.arange(0, G)
    token = rows // (WIDTH // 32)
    group = token * 64 + start // 32 + rows % (WIDTH // 32)
    loc = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    off = loc + 14336 * token[:, None]
    a = tl.full((G, 32), 0.0, tl.float32)
    for j in tl.static_range(8):
        val = tl.load(T + off + 2048 * j).to(tl.float32)
        weight = tl.load(W + token * 8 + j)
        a = val * weight[:, None] + a
    U: tl.constexpr = G * 32 // L
    x = tl.reshape(a.to(tl.bfloat16), (U, L))
    high = tl.max(tl.abs(x.to(tl.float32)), 1)
    q = _curve_code(x, high, C, RATIO)
    k = start * (8192 // L) + job * U + tl.arange(0, U)
    tl.store(
        P.to(tl.pointer_type(tl.int8)) + k[:, None] * L + tl.arange(0, L)[None, :],
        q.to(tl.int8),
    )
    tl.store(P + 8388608 + k, high)
    local = _curve_expand(q, high, C, RATIO)
    tl.store(Y + loc, tl.reshape(local, (G, 32)))


@triton.jit
def _curve_step(
    X,
    W,
    S,
    SW,
    R,
    T,
    Ends,
    Tiles,
    Lookup,
    V,
    P,
    Y,
    offset,
    WIDTH: tl.constexpr,
    NEXT: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    C: tl.constexpr,
    RATIO: tl.constexpr,
):
    pid = tl.program_id(0)
    TX: tl.constexpr = 2 * WIDTH // G
    DOT: tl.constexpr = 3 * (NEXT // 256)
    lane = pid % (TX + DOT)
    group = pid // (TX + DOT)
    if lane < TX:
        _curve_put(T, V, P, Y, group * TX + lane, offset, WIDTH, G, L, C, RATIO)
    else:
        _column(
            X,
            W,
            S,
            SW,
            R,
            T,
            Ends,
            Tiles,
            Lookup,
            group * DOT + lane - TX,
            offset + WIDTH,
            NEXT,
        )


@triton.jit
def _curve_end(
    T,
    V,
    P,
    Y,
    WIDTH: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    C: tl.constexpr,
    RATIO: tl.constexpr,
):
    _curve_put(T, V, P, Y, tl.program_id(0), 2048 - WIDTH, WIDTH, G, L, C, RATIO)


@triton.jit
def _curve_finish(P, Y, L: tl.constexpr, C: tl.constexpr, RATIO: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    a = _remap(row, 768)
    b = _remap(row - 768 * 256, 768) + 24
    c = _remap(row - 1536 * 256, 512) + 48
    dst = tl.where(row < 768 * 256, a, tl.where(row < 1536 * 256, b, c))
    idx = dst[:, None] * 32 + tl.arange(0, 32)[None, :]
    left = tl.load(Y + idx).to(tl.float32)
    U: tl.constexpr = 1024 // L
    k = tl.program_id(0) * U + tl.arange(0, U)
    q = tl.load(
        P.to(tl.pointer_type(tl.int8)) + k[:, None] * L + tl.arange(0, L)[None, :]
    ).to(tl.int32)
    high = tl.load(P + 8388608 + k).to(tl.float32)
    right = _curve_expand(q, high, C, RATIO)
    tl.store(Y + idx, left + tl.reshape(right, (32, 32)).to(tl.float32))


def run(pair, args, w, config, retain=False, info=None):
    group_size, c, ratio, g, tail = config
    assert group_size in (8, 16, 32, 64) and ratio in (1, 2, 4) and 0 < c <= 127
    assert g in (64, 128, 256, 512) and tail in (16, 32, 64)
    assert (
        pair.words * 2 >= 8192 * 2048 * (group_size + 2) // group_size
        and args[-1].numel() == 383
    )
    assert w.is_contiguous() and w.dtype == torch.float32 and w.numel() == 65536
    own, remote = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    y = torch.empty((8192, 2048), device=w.device, dtype=torch.bfloat16)
    t = torch.empty((65536, 2048), device=w.device, dtype=y.dtype)
    mat = (*args[:5], t, *args[5:])
    opt = dict(num_warps=16, num_stages=2, enable_fp_fusion=False)
    ops = [_tp_first[(383 * 3,)](*mat, 768, **opt)]
    for start, nxt in ((0, 768), (768, 512)):
        grid = 128 * (1536 // g + 3 * (nxt // 256))
        ops.append(
            _curve_step[(grid,)](
                *mat, w, remote, y, start, 768, nxt, g, group_size, c, ratio, **opt
            )
        )
    ops.append(
        _curve_end[(256 * 512 // tail,)](
            t,
            w,
            remote,
            y,
            512,
            tail,
            group_size,
            c,
            ratio,
            num_warps=4,
            enable_fp_fusion=False,
        )
    )
    pair.fence()
    ops.append(
        _curve_finish[(16384,)](
            own, y, group_size, c, ratio, num_warps=4, enable_fp_fusion=False
        )
    )
    if info is not None:
        info.update(
            {
                j: dict(reg=k.n_regs, spill=k.n_spills, shared=k.metadata.shared)
                for j, k in enumerate(ops)
            }
        )
    return (y, t) if retain else y
