"""Research-only upper bound on grouped expert ownership.

Each rank projects 32768 routes, covering a contiguous interval in the sorted
expert stream. Up to one expert can straddle the exact midpoint. This changes
the reduction tree, but retains the two 384-wide activation scales. A token may
now have a partial sum on both dies. Co-schedule each completed channel stripe
with the next Down panel, retaining a private two-slot receive buffer.
"""

import torch
import triton
import triton.language as tl

import seq_interleave as cols
import tp_float as codec
from tp_precision import _unzip


@triton.jit
def _send(
    T, W, J, P, Y, job, start, WIDTH: tl.constexpr, G: tl.constexpr, PACK: tl.constexpr
):
    row = job * G + tl.arange(0, G)
    t = row // (WIDTH // 32)
    off = start // 32 + row % (WIDTH // 32)
    group = t * 64 + off
    col = off[:, None] * 32 + tl.arange(0, 32)[None, :]
    idx = col + t[:, None] * 2048
    acc = tl.full((G, 32), 0.0, tl.float32)
    for k in tl.static_range(8):
        route = tl.load(J + 8 * t + k)
        w = tl.load(W + 8 * t + k)
        z = tl.load(T + col + route[:, None] * 2048, (route >= 0)[:, None], 0.0)
        acc = z.to(tl.float32) * w[:, None] + acc
    x = acc.to(tl.bfloat16)
    if PACK:
        a = tl.abs(x.to(tl.float32))
        d = tl.maximum(8, (tl.max(a, 1).to(tl.int32, bitcast=True) >> 23) - 2)
        bias = (d << 23).to(tl.float32, bitcast=True)
        small = a < bias[:, None]
        raw = (
            (a + tl.where(small, bias[:, None], 0.0))
            .to(tl.bfloat16)
            .to(tl.uint16, bitcast=True)
            .to(tl.int32)
        )
        exp = (raw >> 7) - d[:, None] + tl.where(small, 0, 1)
        sign = (x.to(tl.uint16, bitcast=True) >> 8) & 128
        lo = sign.to(tl.int32) | (raw & 127)
        dst = P.to(tl.pointer_type(tl.uint8))
        tl.store(dst + idx, lo.to(tl.uint8))
        codec._store_exp(dst, group, exp, G, 32, 2)
        tl.store(dst + 20971520 + group, d.to(tl.uint8))
        tl.store(Y + idx, codec._unshift(lo, exp, d))
    else:
        tl.store(P + idx, x)
        tl.store(Y + idx, x)


@triton.jit
def _mix(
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
    J,
    P,
    Y,
    start,
    PREV: tl.constexpr,
    COLS: tl.constexpr,
    G: tl.constexpr,
    PACK: tl.constexpr,
):
    pid = tl.program_id(0)
    TX: tl.constexpr = 2 * PREV // G
    MAT: tl.constexpr = 3 * (COLS // 256)
    n = pid // (TX + MAT)
    lane = pid % (TX + MAT)
    if lane < TX:
        _send(T, W, J, P, Y, n * TX + lane, start, PREV, G, PACK)
    else:
        cols._col(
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
            n * MAT + lane - TX,
            start + PREV,
            COLS,
        )


@triton.jit
def _drain(T, W, J, P, Y, COLS: tl.constexpr, G: tl.constexpr, PACK: tl.constexpr):
    _send(T, W, J, P, Y, tl.program_id(0), 2048 - COLS, COLS, G, PACK)


@triton.jit
def _add(B, Y, R: tl.constexpr, PACK: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    own = tl.load(Y + i).to(tl.float32)
    if PACK:
        p = B.to(tl.pointer_type(tl.uint8))
        lo = tl.load(p + i).to(tl.int32)
        idx = row[:, None] * 8 + tl.arange(0, 8)[None, :]
        bits = tl.load(p + 16777216 + idx).to(tl.int32)
        e = _unzip(_unzip(bits, R, 16, 4), R, 32, 2)
        d = tl.load(p + 20971520 + row).to(tl.int32)
        other = codec._unshift(lo, e, d)
    else:
        other = tl.load(B + i).to(tl.float32)
    tl.store(Y + i, own + other)


def execute(
    pair,
    args,
    w,
    slots,
    widths=(512, 768, 512, 256),
    g=128,
    pack=True,
    drain=16,
    info=None,
    retain=False,
):
    assert sum(widths) == 2048 and min(widths) > 0 and all(k % 256 == 0 for k in widths)
    assert (
        pair.words >= 16777216 and g in (32, 64, 128, 256) and drain in (8, 16, 32, 64)
    )
    assert (
        slots.shape == (8192, 8)
        and slots.is_contiguous()
        and slots.dtype == torch.int32
    )
    assert w.numel() == 65536 and w.is_contiguous() and w.dtype == torch.float32
    x, a, b, s, d, r, ends, tiles, look = args
    assert look.numel() == 383 and x.shape == (65536, 384)
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    y = torch.empty((8192, 2048), device=x.device, dtype=torch.bfloat16)
    t = torch.empty((32768, 2048), device=x.device, dtype=y.dtype)
    ma = x, a, b, s, d, r, t, ends, tiles, look
    tx = w, slots, peer, y
    spec = dict(num_warps=8, num_stages=2, enable_fp_fusion=False)
    kernels = [cols._piece[(384 * (widths[0] // 256),)](*ma, 0, widths[0], **spec)]
    start = 0
    for prev, current in zip(widths, widths[1:]):
        n = 128 * (2 * prev // g + 3 * (current // 256))
        kernels.append(_mix[(n,)](*ma, *tx, start, prev, current, g, pack, **spec))
        start += prev
    kernels.append(
        _drain[(256 * widths[-1] // drain,)](
            t, *tx, widths[-1], drain, pack, num_warps=4, enable_fp_fusion=False
        )
    )
    pair.fence()
    kernels.append(_add[(16384,)](own, y, 32, pack, num_warps=4))
    if info is not None:
        info["resources"] = [
            dict(reg=k.n_regs, spill=k.n_spills, smem=k.metadata.shared)
            for k in kernels
        ]
    return (y, t) if retain else y
