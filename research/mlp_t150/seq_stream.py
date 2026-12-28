"""Do more than two unequal stripes help? Measure against direct full BF16 as well.

Only a finished output stripe is consumed. Preserve group boundaries and the
same BF16 weighted sum before the communication codec. No floating atomics.
"""

import torch
import triton
import triton.language as tl
import seq_interleave as stripe
import seq_push


@triton.jit
def _transfer(
    T, W, P, Y, job, start, WIDTH: tl.constexpr, G: tl.constexpr, PLAIN: tl.constexpr
):
    if PLAIN:
        k = job * G + tl.arange(0, G)
        token = k // (WIDTH // 32)
        loc = token * 2048 + start + (k % (WIDTH // 32)) * 32
        i = loc[:, None] + tl.arange(0, 32)[None, :]
        ptr = i + 14336 * token[:, None]
        acc = tl.full((G, 32), 0.0, tl.float32)
        for t in tl.static_range(8):
            x = tl.load(T + ptr + 2048 * t).to(tl.float32)
            w = tl.load(W + token * 8 + t)
            acc = acc + x * w[:, None]
        value = acc.to(tl.bfloat16)
        tl.store(Y + i, value)
        tl.store(P + i, value)
    else:
        h = P.to(tl.pointer_type(tl.uint8)) + 8388608
        stripe._reduce_send(T, W, h, P, Y, job, start, WIDTH, G, True)


@triton.jit
def _overlap(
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
    start,
    PREV: tl.constexpr,
    COLS: tl.constexpr,
    G: tl.constexpr,
    PLAIN: tl.constexpr,
):
    pid = tl.program_id(0)
    TX: tl.constexpr = PREV // G
    MAT: tl.constexpr = 3 * (COLS // 256)
    n = pid // (TX + MAT)
    lane = pid % (TX + MAT)
    if lane < TX:
        _transfer(T, W, P, Y, n * TX + lane, start, PREV, G, PLAIN)
    else:
        stripe._col(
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
def _last(T, W, P, Y, COLS: tl.constexpr, G: tl.constexpr, PLAIN: tl.constexpr):
    _transfer(T, W, P, Y, tl.program_id(0), 2048 - COLS, COLS, G, PLAIN)


@triton.jit
def _read_plain(B, Y):
    loc = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(Y + loc, tl.load(B + loc))


def run(pair, args, w, widths, g=128, plain=False, drain=16, info=None, retain=False):
    assert sum(widths) == 2048 and min(widths) > 0 and all(k % 256 == 0 for k in widths)
    assert g in (64, 128, 256) and drain in (8, 16, 32, 64)
    assert w.dtype == torch.float32 and w.is_contiguous() and w.numel() == 32768
    assert pair.words >= 8388608
    rank = pair.rank
    x, a, b, s, d, r, ends, tiles, look = args
    assert look.numel() == 383 and x.shape == (65536, 384)
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    out = torch.empty((8192, 2048), device=x.device, dtype=torch.bfloat16)
    t = torch.empty((32768, 2048), device=x.device, dtype=out.dtype)
    local, remote = out.chunk(2)[rank], out.chunk(2)[1 - rank]
    mat = x, a, b, s, d, r, t, ends, tiles, look
    send = w, peer, local
    opts = dict(num_warps=8, num_stages=2, enable_fp_fusion=False)
    txopts = dict(num_warps=4, enable_fp_fusion=False)
    code = [stripe._piece[(384 * (widths[0] // 256),)](*mat, 0, widths[0], **opts)]
    start = 0
    for prev, current in zip(widths, widths[1:]):
        groups = 128 * (prev // g + 3 * (current // 256))
        code.append(
            _overlap[(groups,)](*mat, *send, start, prev, current, g, plain, **opts)
        )
        start += prev
    assert start + widths[-1] == 2048
    code.append(
        _last[(128 * widths[-1] // drain,)](
            t, *send, widths[-1], drain, plain, **txopts
        )
    )
    pair.fence()
    if plain:
        _read_plain[(8192,)](own, remote, num_warps=4)
    else:
        seq_push._inflate_one[(8192,)](own, remote, remote, 32, 0, num_warps=4)
    if info is not None:
        info["resources"] = [
            dict(reg=a.n_regs, spill=a.n_spills, shared=a.metadata.shared) for a in code
        ]
    return (out, t) if retain else out
