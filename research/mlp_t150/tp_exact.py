"""Guarded bit-preserving packing of the local BF16 sum.

Rank two only. One byte-plane for sign and fraction, two values per byte
of exponent distance, a shared high exponent, and either a fifth bit or
one high-nibble exception per group. The last aligned word is an in-band
overflow field. Both endpoints take a full-precision retry on overflow.
A host guard is present in every timed guarded run. No Decode use.
"""

import torch
import triton
import triton.language as tl

import tp_codec as tc
from tp_precision import _zip, _unzip, _both_words


@triton.jit
def _encode_group(
    X,
    W,
    A,
    End: tl.constexpr,
    R: tl.constexpr,
    G: tl.constexpr,
    E: tl.constexpr,
    REDUCE: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    pos = tl.arange(0, G)
    i = row[:, None] * G + pos[None, :]
    x = tc._local(X, W, i, R, G, REDUCE)
    b = x.to(tl.uint16, bitcast=True).to(tl.int32)
    exp = (b >> 7) & 255
    high = tl.max(exp, 1)
    delta = high[:, None] - exp
    data = (b & 127) | ((b >> 8) & 128)
    tl.store(A + i, data.to(tl.uint8))
    j = row[:, None] * (G // 2) + tl.arange(0, G // 2)[None, :]
    tl.store(A + 16777216 + j, _zip(delta & 15, R, G, 4).to(tl.uint8))
    tl.store(A + 25165824 + row, high.to(tl.uint8))
    if E == 5:
        hi = _zip((delta >> 4) & 1, R, G, 1)
        dst = _zip(_zip(hi, R, G // 2, 2), R, G // 4, 4)
        t = row[:, None] * (G // 8) + tl.arange(0, G // 8)[None, :]
        tl.store(A + 25165824 + 16777216 // G + t, dst.to(tl.uint8))
        failed = tl.max(delta, 1) > 31
    else:
        tl.static_assert(E == 4)
        patch = tl.max(tl.where(delta >= 16, (delta >> 4) * G + pos[None, :], 0), 1)
        tl.store(A + 25165824 + 16777216 // G + row, patch.to(tl.uint8))
        failed = (patch > 255) | (tl.sum((delta >= 16).to(tl.int32), 1) > 1)
    if tl.max(failed.to(tl.int32), 0) > 0:
        tl.atomic_or((A + End).to(tl.pointer_type(tl.int32)), 1, sem="relaxed")


@triton.jit
def _bits(data, dist, high):
    b = ((data & 128) << 8) | ((high[:, None] - dist) << 7) | (data & 127)
    return b.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)


@triton.jit
def _decode_sum(A, T, Out, R: tl.constexpr, G: tl.constexpr, E: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    pos = tl.arange(0, G)
    i = rows[:, None] * G + pos[None, :]
    j = rows[:, None] * (G // 2) + tl.arange(0, G // 2)[None, :]
    d0, d1 = _both_words(A, T, i)
    a, b = _both_words(A, T, 16777216 + j)
    h0, h1 = _both_words(A, T, 25165824 + rows)
    s0 = _unzip(a, R, G, 4)
    s1 = _unzip(b, R, G, 4)
    if E == 5:
        t = rows[:, None] * (G // 8) + tl.arange(0, G // 8)[None, :]
        c, e = _both_words(A, T, 25165824 + 16777216 // G + t)
        f0 = _unzip(_unzip(_unzip(c, R, G // 4, 4), R, G // 2, 2), R, G, 1)
        f1 = _unzip(_unzip(_unzip(e, R, G // 4, 4), R, G // 2, 2), R, G, 1)
    else:
        m0, m1 = _both_words(A, T, 25165824 + 16777216 // G + rows)
        f0 = tl.where(pos[None, :] == (m0[:, None] & (G - 1)), m0[:, None] // G, 0)
        f1 = tl.where(pos[None, :] == (m1[:, None] & (G - 1)), m1[:, None] // G, 0)
    v0 = _bits(d0, s0 | (f0 << 4), h0)
    v1 = _bits(d1, s1 | (f1 << 4), h1)
    tl.store(Out + i, v0 + v1)


def wire(e, g):
    assert e in (4, 5) and g in (8, 16, 32, 64, 128, 256, 512)
    return 3 * tc.TOTAL // 2 + tc.TOTAL // g + tc.TOTAL // (g if e == 4 else 8) + 256


def send(x, w, e, g, b=512, warps=4, red=True, res=None):
    assert (
        x.is_contiguous()
        and x.dtype == torch.bfloat16
        and x.numel() == tc.TOTAL * (8 if red else 1)
    )
    assert not red or (
        w.dtype == torch.float32 and w.numel() == 65536 and w.is_contiguous()
    )
    assert 2048 % b == 0 and b % g == 0
    val = torch.empty(wire(e, g), device=x.device, dtype=torch.uint8)
    val[-256:].zero_()
    obj = _encode_group[(tc.TOTAL // b,)](
        x,
        w,
        val,
        val.numel() - 256,
        b // g,
        g,
        e,
        red,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    if res is not None:
        res["send"] = dict(
            regs=obj.n_regs, shared=obj.metadata.shared, spills=obj.n_spills
        )
    return val


def receive(a, s, e, g, b=1024, warps=4, res=None):
    assert a.data_ptr() != s.data_ptr() and a.numel() == wire(e, g) == s.numel()
    assert a.dtype == s.dtype == torch.uint8 and a.is_contiguous() and s.is_contiguous()
    assert b % g == 0 and tc.TOTAL % b == 0
    y = torch.empty((8192, 2048), device=a.device, dtype=torch.bfloat16)
    obj = _decode_sum[(tc.TOTAL // b,)](
        a, s, y, b // g, g, e, num_warps=warps, enable_fp_fusion=False
    )
    if res is not None:
        res["recv"] = dict(
            regs=obj.n_regs, shared=obj.metadata.shared, spills=obj.n_spills
        )
    return y


def guarded(
    x, w, e, g, collective, retry, stats=None, res=None, b=512, rb=1024, warps=4, rw=4
):
    v = send(x, w, e, g, b, warps, res=res)
    t = collective(v)
    warning = int(t[-256].item())
    assert 0 <= warning <= 2
    if stats is not None:
        stats.append(warning)
    if warning:
        return retry()
    return receive(v, t, e, g, rb, rw, res)
