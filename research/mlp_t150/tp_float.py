"""Preserve BF16 significands near each group peak. Encode the tail as subnormals.

One sign bit and seven fraction bits per element, 1..4 exponent bits, and
one 8-bit maximum exponent per group. For a group with largest exponent h
and E explicit bits the normal interval is [h-(2**E-2),h]. Values below
this interval use evenly spaced subnormals and ties-to-even conversion.
"""

import torch
import triton
import triton.language as tl
import tp_codec as tc
from tp_precision import _zip, _unzip, _both_words


@triton.jit
def _store_exp(T, row, e, R: tl.constexpr, G: tl.constexpr, E: tl.constexpr):
    if E == 2 or E == 3:
        pair = _zip(e & 3, R, G, 2)
        high = _zip(pair, R, G // 2, 4)
        idx = row[:, None] * (G // 4) + tl.arange(0, G // 4)[None, :]
        tl.store(T + 16777216 + idx, high.to(tl.uint8))
    if E == 1 or E == 3:
        pair1 = _zip(e >> (E - 1), R, G, 1)
        group1 = _zip(pair1, R, G // 2, 2)
        high1 = _zip(group1, R, G // 4, 4)
        idx1 = row[:, None] * (G // 8) + tl.arange(0, G // 8)[None, :]
        tl.store(T + 16777216 + 2097152 * (E - 1) + idx1, high1.to(tl.uint8))
    if E == 4:
        pair4 = _zip(e, R, G, 4)
        idx4 = row[:, None] * (G // 2) + tl.arange(0, G // 2)[None, :]
        tl.store(T + 16777216 + idx4, pair4.to(tl.uint8))


@triton.jit
def _read_exp(X, Y, row, R: tl.constexpr, G: tl.constexpr, E: tl.constexpr):
    if E == 2 or E == 3:
        idx = row[:, None] * (G // 4) + tl.arange(0, G // 4)[None, :]
        a, b = _both_words(X, Y, 16777216 + idx)
        s = _unzip(_unzip(a, R, G // 2, 4), R, G, 2)
        t = _unzip(_unzip(b, R, G // 2, 4), R, G, 2)
        if E == 2:
            return s, t
    if E == 1 or E == 3:
        idx1 = row[:, None] * (G // 8) + tl.arange(0, G // 8)[None, :]
        c, d = _both_words(X, Y, 16777216 + 2097152 * (E - 1) + idx1)
        u = _unzip(_unzip(_unzip(c, R, G // 4, 4), R, G // 2, 2), R, G, 1)
        w = _unzip(_unzip(_unzip(d, R, G // 4, 4), R, G // 2, 2), R, G, 1)
        if E == 1:
            return u, w
        else:
            return s | (u << 2), t | (w << 2)
    if E == 4:
        idx4 = row[:, None] * (G // 2) + tl.arange(0, G // 2)[None, :]
        x, y = _both_words(X, Y, 16777216 + idx4)
        return _unzip(x, R, G, 4), _unzip(y, R, G, 4)


@triton.jit
def _shrink(
    X, W, T, R: tl.constexpr, G: tl.constexpr, E: tl.constexpr, REDUCE: tl.constexpr
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * G + tl.arange(0, G)[None, :]
    x = tc._local(X, W, i, R, G, REDUCE)
    a = tl.abs(x.to(tl.float32))
    # Keep the minimum subnormal step normal in FP32 for tiny/all-zero rows.
    d = tl.maximum(8, (tl.max(a, 1).to(tl.int32, bitcast=True) >> 23) - ((1 << E) - 2))
    bias = (d << 23).to(tl.float32, bitcast=True)
    small = a < bias[:, None]
    # Adding the first normal aligns a small magnitude's bits to exactly
    # the required subnormal rounding grid. A carry represents the first normal.
    aligned = (a + tl.where(small, bias[:, None], 0.0)).to(tl.bfloat16)
    bits = aligned.to(tl.uint16, bitcast=True).to(tl.int32)
    code_exp = (bits >> 7) - d[:, None] + tl.where(small, 0, 1)
    sign = (x.to(tl.uint16, bitcast=True) >> 8) & 128
    tl.store(T + i, (sign.to(tl.int32) | (bits & 127)).to(tl.uint8))
    tl.store(T + 16777216 + E * 2097152 + row, d.to(tl.uint8))
    _store_exp(T, row, code_exp, R, G, E)


@triton.jit
def _unshift(lo, exp, d):
    sub = exp == 0
    offset = d[:, None] + tl.where(sub, 0, exp - 1)
    u = ((offset << 23) | ((lo & 127) << 16)).to(tl.float32, bitcast=True)
    bias = (d << 23).to(tl.float32, bitcast=True)
    magnitude = u - tl.where(sub, bias[:, None], 0.0)
    return (magnitude.to(tl.int32, bitcast=True) | ((lo & 128) << 24)).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _combine(X, Y, Out, R: tl.constexpr, G: tl.constexpr, E: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * G + tl.arange(0, G)[None, :]
    a, b = _both_words(X, Y, i)
    u, v = _read_exp(X, Y, row, R, G, E)
    d0, d1 = _both_words(X, Y, 16777216 + E * 2097152 + row)
    tl.store(Out + i, _unshift(a, u, d0) + _unshift(b, v, d1))


def wire(e, g):
    assert e in (1, 2, 3, 4) and g in (8, 16, 32, 64, 128, 256, 512, 1024)
    return tc.TOTAL + e * (tc.TOTAL // 8) + tc.TOTAL // g


def send(x, w, e, g, block=512, warps=4, reduce=True, res=None):
    assert (
        block % g == 0
        and 2048 % block == 0
        and x.is_contiguous()
        and x.dtype == torch.bfloat16
    )
    assert x.numel() == tc.TOTAL * (8 if reduce else 1)
    assert not reduce or (
        w.dtype == torch.float32 and w.numel() == 8192 * 8 and w.is_contiguous()
    )
    a = torch.empty(wire(e, g), device=x.device, dtype=torch.uint8)
    k = _shrink[(tc.TOTAL // block,)](
        x, w, a, block // g, g, e, reduce, num_warps=warps, enable_fp_fusion=False
    )
    if res is not None:
        res.update(
            pack=dict(regs=k.n_regs, shared=k.metadata.shared, spills=k.n_spills)
        )
    return a


def receive(a, y, e, g, block=1024, warps=4, res=None):
    assert (
        a.data_ptr() != y.data_ptr()
        and a.numel() == wire(e, g) == y.numel()
        and block % g == 0
    )
    assert a.is_contiguous() and y.is_contiguous() and a.dtype == y.dtype == torch.uint8
    out = torch.empty((8192, 2048), device=a.device, dtype=torch.bfloat16)
    k = _combine[(tc.TOTAL // block,)](
        a, y, out, block // g, g, e, num_warps=warps, enable_fp_fusion=False
    )
    if res is not None:
        res.update(
            unpack=dict(regs=k.n_regs, shared=k.metadata.shared, spills=k.n_spills)
        )
    return out


def run(x, w, e, g, collective, b=512, w0=4, rb=1024, w1=4, res=None):
    a = send(x, w, e, g, b, w0, res=res)
    return receive(a, collective(a), e, g, rb, w1, res=res)
