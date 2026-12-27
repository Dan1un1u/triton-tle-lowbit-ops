"""Downstream of ordered 8-way reduction only. Nine value bits plus one exponent/group.

E2M6 permits three normal binades and an evenly spaced subnormal region.
Ties round to even with saturation, including carries at the group maximum.
The physical 9 bits are 1 sign + 7 low magnitude bits, and 1 bit plane.
"""

import torch
import triton
import triton.language as tl

import tp_float as fp
import tp_codec as tc
from tp_precision import _both_words
from tp_reference import power_grid


def reference(x, g):
    # Independent exponent and rounding; no bit casts or wire representation.
    u = x.float().reshape(-1, g)
    _, e = torch.frexp(u.abs())
    low = (e.amax(1, True) - 3).clamp_min(-119)
    hi = power_grid(u.device)[(low + 126).long()]
    spacing = power_grid(u.device)[(torch.maximum(low, e - 1) + 120).long()]
    z = (u / spacing).round() * spacing
    peak = hi * 7.9375
    return torch.minimum(peak, torch.maximum(-peak, z)).reshape_as(x)


@triton.jit
def _nine_send(X, W, T, R: tl.constexpr, G: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * G + tl.arange(0, G)[None, :]
    x = tc._local(X, W, i, R, G, True)
    a = tl.abs(x.to(tl.float32))
    d = tl.maximum(8, (tl.max(a, 1).to(tl.int32, bitcast=True) >> 23) - 2)
    bias = (d << 23).to(tl.float32, bitcast=True)
    small = a < bias[:, None]
    mant = (a + tl.where(small, bias[:, None], 0.0)).to(tl.int32, bitcast=True)
    # 17 discarded bits, RNE in the shifted positive coordinate.
    rounded = (mant + 65535 + ((mant >> 17) & 1)) >> 17
    mag = tl.minimum(255, rounded - (d[:, None] << 6) + tl.where(small, 0, 64))
    sign = (x.to(tl.uint16, bitcast=True) >> 8) & 128
    tl.store(T + i, (sign.to(tl.int32) | (mag & 127)).to(tl.uint8))
    tl.store(T + 18874368 + row, d.to(tl.uint8))
    fp._store_exp(T, row, mag >> 7, R, G, 1)


@triton.jit
def _expand(a, h, d):
    e = ((a >> 6) & 1) | (h << 1)
    sub = e == 0
    bias = (d << 23).to(tl.float32, bitcast=True)
    ex = d[:, None] + tl.where(sub, 0, e - 1)
    v = ((ex << 23) | ((a & 63) << 17)).to(tl.float32, bitcast=True)
    mag = v - tl.where(sub, bias[:, None], 0.0)
    return (mag.to(tl.int32, bitcast=True) | ((a & 128) << 24)).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _nine_sum(X, Y, Out, R: tl.constexpr, G: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * G + tl.arange(0, G)[None, :]
    a, b = _both_words(X, Y, i)
    u, v = fp._read_exp(X, Y, row, R, G, 1)
    d0, d1 = _both_words(X, Y, 18874368 + row)
    tl.store(Out + i, _expand(a, u, d0) + _expand(b, v, d1))


def run(x, w, g, collective, b=512, w0=4, rb=1024, w1=4, res=None):
    assert x.dtype == torch.bfloat16 and x.shape == (65536, 2048) and x.is_contiguous()
    assert w.dtype == torch.float32 and w.numel() == 65536 and w.is_contiguous()
    assert g in (8, 16, 32, 64, 128, 256, 512) and b % g == 0 and rb % g == 0
    buf = torch.empty(fp.wire(1, g), device=x.device, dtype=torch.uint8)
    out = torch.empty((8192, 2048), device=x.device, dtype=x.dtype)
    p = _nine_send[(tc.TOTAL // b,)](
        x, w, buf, b // g, g, num_warps=w0, enable_fp_fusion=False
    )
    peer = collective(buf)
    assert (
        buf.shape == peer.shape
        and buf.dtype == peer.dtype
        and buf.data_ptr() != peer.data_ptr()
    )
    q = _nine_sum[(tc.TOTAL // rb,)](
        buf, peer, out, rb // g, g, num_warps=w1, enable_fp_fusion=False
    )
    if res is not None:
        for key, obj in (("pack", p), ("unpack", q)):
            res[key] = dict(
                regs=obj.n_regs, spills=obj.n_spills, shared=obj.metadata.shared
            )
    return out
