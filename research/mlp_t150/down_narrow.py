"""Research: narrow the 65536 x 2048 Down partial before the eight-route merge.

All branches retain INT32 accumulation, the original per-channel scales and
the original BF16 projection rounding. Mode 1 is a deliberately inaccurate
byte-only speed bound, never a quality or model candidate.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _write(
    Out,
    A,
    idx,
    n,
    v,
    s,
    mask,
    M: tl.constexpr,
    N: tl.constexpr,
    F: tl.constexpr,
    G: tl.constexpr,
):
    off = idx[:, None] * 2048 + (n + tl.arange(0, N))[None, :]
    if F == 0:
        tl.store(Out + off, v, mask[:, None])
    elif F == 1:
        bits = v.to(tl.uint16, bitcast=True)
        if G == 1:
            tl.store(Out + off, (bits >> 8).to(tl.uint8), mask[:, None])
        elif G == 2 or G == 4:
            p, q = tl.split(tl.reshape(bits, (M, N // 2, 2)))
            halves = (p >> 8) | (q & 65280)
            if G == 2:
                k = idx[:, None] * 1024 + (n // 2 + tl.arange(0, N // 2))[None, :]
                tl.store(Out.to(tl.pointer_type(tl.uint16)) + k, halves, mask[:, None])
            else:
                a, b = tl.split(tl.reshape(halves, (M, N // 4, 2)))
                dwords = a.to(tl.uint32) | (b.to(tl.uint32) << 16)
                k = idx[:, None] * 512 + (n // 4 + tl.arange(0, N // 4))[None, :]
                tl.store(Out.to(tl.pointer_type(tl.uint32)) + k, dwords, mask[:, None])
        elif G == 8:
            y = (v.to(tl.float32).to(tl.uint32, bitcast=True) >> 24).to(tl.uint8)
            tl.store(Out + off, y, mask[:, None])
        else:
            # A tile in output column order; scatter only inside each band.
            off = (n // N) * 65536 * N + idx[:, None] * N + tl.arange(0, N)[None, :]
            tl.store(Out + off, (bits >> 8).to(tl.uint8), mask[:, None])
    elif F == 12:
        # E4M7 relative to the routed hidden scale, no output statistics.
        # 0 denotes signed zero. Nonzero magnitudes cover 16 binades.
        origin = tl.maximum(
            1, tl.minimum(239, (s.to(tl.int32, bitcast=True) >> 23) - G)
        )
        bits = v.to(tl.uint16, bitcast=True).to(tl.int32)
        mag = tl.maximum(0, tl.minimum(2047, (bits & 32767) - (origin[:, None] << 7)))
        high = (mag >> 7).to(tl.uint8)
        lo, hi = tl.split(tl.reshape(high, (M, N // 2, 2)))
        tl.store(
            Out + off, ((mag & 127) | ((bits >> 8) & 128)).to(tl.uint8), mask[:, None]
        )
        half = idx[:, None] * 1024 + (n // 2 + tl.arange(0, N // 2))[None, :]
        tl.store(Out + 134217728 + half, lo | (hi << 4), mask[:, None])
        if n == 0:
            tl.store(A + idx, origin.to(tl.uint8), mask)
    else:
        vv = tl.reshape(v.to(tl.float32), (M, N // G, G))
        peak = tl.max(tl.abs(vv), 2)
        step = peak * (1.0 / 127.0)
        q = tl.maximum(
            -127.0, tl.minimum(127.0, vv / tl.where(step > 0, step, 1.0)[:, :, None])
        )
        q = ((q + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000).to(tl.uint8)
        tl.store(Out + off, tl.reshape(q, (M, N)), mask[:, None])
        gp = idx[:, None] * (2048 // G) + (n // G + tl.arange(0, N // G))[None, :]
        tl.store(A + gp, peak, mask[:, None])


@triton.jit
def _project(
    X,
    W,
    S,
    SW,
    R,
    Out,
    A,
    expert,
    low,
    end,
    n,
    M: tl.constexpr,
    N: tl.constexpr,
    F: tl.constexpr,
    G: tl.constexpr,
):
    start = tl.minimum(low, 65536 - M)
    a = tl.make_block_ptr(X, (65536, 384), (384, 1), (start, 0), (M, 64), (1, 0))
    b = tl.make_block_ptr(
        W + expert * 2048 * 384, (384, 2048), (1, 384), (0, n), (64, N), (0, 1)
    )
    rows = start + tl.arange(0, M)
    active = (rows >= low) & (rows < end)
    ws = tl.load(SW + expert * 2048 + n + tl.arange(0, N)).to(tl.float32)
    dst = tl.load(R + rows).to(tl.int32)
    scale = tl.load(S + rows).to(tl.float32)
    acc = tl.full((M, N), 0, tl.int32)
    for i in range(6):
        x = tl.load(a)
        w = tl.load(b)
        acc = tl.dot(x, w, acc, out_dtype=tl.int32)
        a = tl.advance(a, (0, 64))
        b = tl.advance(b, (64, 0))
    out = (acc.to(tl.float32) * scale[:, None] * ws[None, :]).to(tl.bfloat16)
    _write(Out, A, dst, n, out, scale, active, M, N, F, G)


@triton.jit
def _narrow(
    X,
    W,
    S,
    SW,
    R,
    Out,
    A,
    Ends,
    Tiles,
    Owners,
    M: tl.constexpr,
    N: tl.constexpr,
    F: tl.constexpr,
    G: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // (2048 // N)
    n = (pid % (2048 // N)) * N
    expert = tl.load(Owners + tile)
    if expert < 128:
        left = tl.load(Ends + expert - 1, expert > 0, 0)
        end = tl.load(Ends + expert)
        loc = tl.load(Tiles + expert - 1, expert > 0, 0)
        low = left + (tile - loc) * M
        if end - low <= M // 2:
            _project(X, W, S, SW, R, Out, A, expert, low, end, n, M // 2, N, F, G)
        else:
            _project(X, W, S, SW, R, Out, A, expert, low, end, n, M, N, F, G)


@triton.jit
def _merge_read(X, A, slot, col, B: tl.constexpr, F: tl.constexpr, G: tl.constexpr):
    if F == 1 and G == 16:
        v = tl.load(X + (col // B) * 65536 * B + slot * B + tl.arange(0, B))
    else:
        v = tl.load(X + slot * 2048 + col + tl.arange(0, B))
    if F == 0:
        return v.to(tl.float32)
    elif F == 1:
        return (v.to(tl.int32) << 24).to(tl.float32, bitcast=True)
    elif F == 12:
        origin = tl.load(A + slot).to(tl.int32)
        h = tl.load(X + 134217728 + slot * 1024 + col // 2 + tl.arange(0, B // 2))
        exp = tl.reshape(tl.join(h & 15, h >> 4), (B,)).to(tl.int32)
        c = v.to(tl.int32)
        mag = (exp << 7) | (c & 127)
        bf = tl.where(mag == 0, 0, mag + (origin << 7)) | ((c & 128) << 8)
        return (bf << 16).to(tl.float32, bitcast=True)
    else:
        p = tl.load(A + slot * (2048 // G) + col // G + tl.arange(0, B // G)).to(
            tl.float32
        )
        q = tl.reshape(v.to(tl.int8).to(tl.float32), (B // G, G))
        y = (q * (p[:, None] * (1.0 / 127.0))).to(tl.bfloat16)
        return tl.reshape(y.to(tl.float32), (B,))


@triton.jit
def _weighted(X, A, W, Y, B: tl.constexpr, F: tl.constexpr, G: tl.constexpr):
    pid = tl.program_id(0)
    token = pid // (2048 // B)
    col = pid % (2048 // B) * B
    z = tl.full((B,), 0.0, tl.float32)
    for i in tl.static_range(8):
        slot = token * 8 + i
        v = _merge_read(X, A, slot, col, B, F, G)
        z = z + v * tl.load(W + slot)
    tl.store(Y + pid * B + tl.arange(0, B), z)


def project(c, plan, f, g, n=512, res=None, warp_count=None):
    assert (
        n in (128, 256, 512) and f in (0, 1, 8, 12) and (f != 8 or g in (4, 8, 16, 32))
    )
    d = c.q.device
    o = torch.empty(
        134217728 * (3 if f == 12 else 2) // 2,
        device=d,
        dtype=torch.uint8 if f else torch.bfloat16,
    )
    a = (
        torch.empty(65536, device=d, dtype=torch.uint8)
        if f == 12
        else torch.empty(134217728 // g, device=d, dtype=torch.bfloat16)
        if f == 8
        else o
    )
    k = _narrow[(plan[-1].numel() * (2048 // n),)](
        c.q,
        c.w2_weight,
        c.s,
        c.w2_weight_scale,
        c.routes,
        o,
        a,
        *plan,
        128,
        n,
        f,
        g,
        num_warps=(warp_count or n // 32),
        num_stages=1,
        enable_fp_fusion=False,
    )
    if res is not None:
        res.update(
            projection=dict(reg=k.n_regs, spills=k.n_spills, shared=k.metadata.shared)
        )
    return o, a


def merge(c, o, a, f, g, b=512, warps=4, res=None):
    dst = torch.empty_like(c.out)
    k = _weighted[(16777216 // b,)](
        o, a, c.weights, dst, b, f, g, num_warps=warps, enable_fp_fusion=False
    )
    if res is not None:
        res.update(
            merge=dict(reg=k.n_regs, spills=k.n_spills, shared=k.metadata.shared)
        )
    return dst
