"""Separate precision of a TP partial from precision of the group peak.

This is an optional algorithm, never enabled by the stock command.
Integer codes are signed and have 8, 9, or 10 bits. Extra bits are
packed row-major into their own byte plane, one byte per 8 or 4 items.
Peak is either the exact BF16 value or an upward-rounded E5M3 magnitude.
"""

import torch
import triton
import triton.language as tl
import tp_codec as tc


@triton.jit
def _zip(x, R: tl.constexpr, G: tl.constexpr, SHIFT: tl.constexpr):
    lo, hi = tl.split(tl.reshape(x, (R, G // 2, 2)))
    return lo | (hi << SHIFT)


@triton.jit
def _unzip(x, R: tl.constexpr, G: tl.constexpr, SHIFT: tl.constexpr):
    return tl.reshape(tl.join(x & ((1 << SHIFT) - 1), x >> SHIFT), (R, G))


@triton.jit
def _pack_head(x, R: tl.constexpr, G: tl.constexpr, N: tl.constexpr):
    # Prepare unsigned high bits of a two's-complement code.
    q = (x >> 8) & ((1 << (N - 8)) - 1)
    if N == 9:
        pair = _zip(q, R, G, 1)
        quad = _zip(pair, R, G // 2, 2)
        return _zip(quad, R, G // 4, 4)
    else:
        pair = _zip(q, R, G, 2)
        return _zip(pair, R, G // 2, 4)


@triton.jit
def _unpack_head(x, R: tl.constexpr, G: tl.constexpr, N: tl.constexpr):
    if N == 9:
        pair = _unzip(x, R, G // 4, 4)
        quad = _unzip(pair, R, G // 2, 2)
        return _unzip(quad, R, G, 1)
    else:
        pair = _unzip(x, R, G // 2, 4)
        return _unzip(pair, R, G, 2)


@triton.jit
def _merge_encode(
    X,
    W,
    T,
    R: tl.constexpr,
    G: tl.constexpr,
    N: tl.constexpr,
    S: tl.constexpr,
    REDUCE: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    pos = row[:, None] * G + tl.arange(0, G)[None, :]
    u = tc._local(X, W, pos, R, G, REDUCE).to(tl.float32)
    v = tl.max(tl.abs(u), 1)
    if S == 8:
        # E5M3 magnitude normalized at 2^-16, no reserved bit patterns.
        # Zero inputs have code zero independent of this positive divisor.
        index = tl.maximum(
            0, tl.minimum(255, ((v.to(tl.int32, bitcast=True) + 1048575) >> 20) - 888)
        )
        peak = ((index + 888) << 20).to(tl.float32, bitcast=True)
        tl.store(T + 2097152 * N + row, index.to(tl.uint8))
    else:
        peak = v
        tl.store((T + 2097152 * N).to(tl.pointer_type(tl.bfloat16)) + row, peak)
    limit: tl.constexpr = (1 << (N - 1)) - 1
    mul = peak * (1.0 / limit)
    denom = tl.where(mul > 0, mul, 1.0)
    q = tl.maximum(-limit, tl.minimum(limit, u / denom[:, None]))
    codes = (q + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000
    tl.store(T + pos, codes.to(tl.uint8))
    if N > 8:
        P: tl.constexpr = G * (N - 8) // 8
        p = row[:, None] * P + tl.arange(0, P)[None, :]
        high = _pack_head(codes, R, G, N)
        tl.store(T + 16777216 + p, high.to(tl.uint8))


@triton.jit
def _both_words(X, Y, index):
    a = tl.load(X + index).to(tl.int32)
    b = (tl.load(Y + index).to(tl.int32) - a) & 255
    return a, b


@triton.jit
def _sum_decode(
    X, Y, Out, R: tl.constexpr, G: tl.constexpr, N: tl.constexpr, S: tl.constexpr
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    pos = row[:, None] * G + tl.arange(0, G)[None, :]
    low0, low1 = _both_words(X, Y, pos)
    if N > 8:
        P: tl.constexpr = G * (N - 8) // 8
        p = row[:, None] * P + tl.arange(0, P)[None, :]
        hi0, hi1 = _both_words(X, Y, 16777216 + p)
        mask: tl.constexpr = 1 << (N - 1)
        q0 = ((low0 | (_unpack_head(hi0, R, G, N) << 8)) ^ mask) - mask
        q1 = ((low1 | (_unpack_head(hi1, R, G, N) << 8)) ^ mask) - mask
    else:
        q0 = low0.to(tl.int8).to(tl.int32)
        q1 = low1.to(tl.int8).to(tl.int32)
    if S == 8:
        s0, s1 = _both_words(X, Y, 2097152 * N + row)
        p0 = ((s0 + 888) << 20).to(tl.float32, bitcast=True)
        p1 = ((s1 + 888) << 20).to(tl.float32, bitcast=True)
    else:
        a = tl.load((X + 2097152 * N).to(tl.pointer_type(tl.uint16)) + row).to(tl.int32)
        b = tl.load((Y + 2097152 * N).to(tl.pointer_type(tl.uint16)) + row).to(tl.int32)
        c = ((b - a) & 255) | (((b & 65280) - (a & 65280)) & 65280)
        p0 = (a << 16).to(tl.float32, bitcast=True)
        p1 = (c << 16).to(tl.float32, bitcast=True)
    limit: tl.constexpr = (1 << (N - 1)) - 1
    value = (q0.to(tl.float32) * p0[:, None] + q1.to(tl.float32) * p1[:, None]) * (
        1.0 / limit
    )
    tl.store(Out + pos, value)


def wire(n, g, s):
    assert n in (8, 9, 10) and s in (8, 16)
    assert g in (4, 8, 16, 32, 64, 128, 256, 512) and (n != 9 or g >= 8)
    return tc.TOTAL * n // 8 + tc.TOTAL // g * s // 8


def send(x, w, n, g, s, block=512, warps=4, reduce=True):
    assert block % g == 0 and 2048 % block == 0
    assert (
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.numel() == tc.TOTAL * (8 if reduce else 1)
    )
    assert not reduce or (
        w.numel() == 8192 * 8 and w.dtype == torch.float32 and w.is_contiguous()
    )
    a = torch.empty(wire(n, g, s), device=x.device, dtype=torch.uint8)
    _merge_encode[(tc.TOTAL // block,)](
        x, w, a, block // g, g, n, s, reduce, num_warps=warps, enable_fp_fusion=False
    )
    return a


def receive(a, y, n, g, s, block=1024, warps=4):
    assert (
        a.data_ptr() != y.data_ptr()
        and a.shape == y.shape
        and a.dtype == y.dtype == torch.uint8
    )
    assert (
        a.is_contiguous()
        and y.is_contiguous()
        and a.numel() == wire(n, g, s)
        and block % g == 0
    )
    output = torch.empty((8192, 2048), dtype=torch.bfloat16, device=a.device)
    _sum_decode[(tc.TOTAL // block,)](
        a, y, output, block // g, g, n, s, num_warps=warps, enable_fp_fusion=False
    )
    return output


def run(x, w, n, g, s, exchange, block=512, warps=4, read=1024, rw=4):
    a = send(x, w, n, g, s, block, warps)
    return receive(a, exchange(a), n, g, s, read, rw)
