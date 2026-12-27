"""Diagnose BF16-dependent quantization. Mathematical and physical granularity are separate."""

import torch
import triton
import triton.language as tl
from mlp_kernels import _two_bf16
from portable.swiglu import _swiglu_codes


def make_table(dev):
    # Positive normal BF16 values. Division by a shared power of two cancels.
    a = torch.arange(128, device=dev, dtype=torch.int32)[:, None] + (127 << 7)
    b = a - torch.arange(1024, device=dev, dtype=torch.int32)[None, :]

    def fp(v):
        return (v << 16).view(torch.float32)

    return (fp(b) / (fp(a) * (1.0 / 127.0))).round().clamp(0, 127).to(torch.int8)


@triton.jit
def _discrete(peak, MODE: tl.constexpr):
    if MODE == 0 or MODE == 6 or MODE == 7:
        return peak * (1.0 / 127.0)
    elif MODE == 1:
        s = peak * (1.0 / 127.0)
        return ((s.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
            tl.float32, bitcast=True
        )
    elif MODE == 2:
        s = peak * (1.0 / 127.0)
        return ((s.to(tl.uint32, bitcast=True) + 0x400000) & 0x7F800000).to(
            tl.float32, bitcast=True
        )
    elif MODE == 3:
        return (peak * (1.0 / 127.0)).to(tl.bfloat16).to(tl.float32)
    elif MODE == 4:
        return peak * (1.0 / 128.0)
    else:
        s = peak * (1.0 / 127.0)
        return ((s.to(tl.uint32, bitcast=True) + 0x4000) & 0x7FFF8000).to(
            tl.float32, bitcast=True
        )


@triton.jit
def _encode(y, peak, scale, LUT, MODE: tl.constexpr):
    if MODE == 6:
        mag = (tl.abs(y).to(tl.uint32, bitcast=True) >> 16).to(tl.int32)
        v = (peak.to(tl.uint32, bitcast=True) >> 16).to(tl.int32)
        diff = v - mag
        ix = (v & 127) * 1024 + diff
        code = tl.load(LUT + ix, (diff < 1024) & (v != 0), 0).to(tl.int32)
        return tl.where(y < 0, -code, code).to(tl.int8)
    elif MODE == 1 or MODE == 2 or MODE == 7:
        ratio = y * (1.0 / tl.where(scale > 0, scale, 1.0))
        t = tl.minimum(127.0, tl.maximum(-127.0, ratio))
        return ((t + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000).to(tl.int8)
    else:
        return _swiglu_codes(y, scale)


@triton.jit
def _row_quant(Z, Scale, Y, LUT, MODE: tl.constexpr, BM: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.arange(0, 128)
    p = row[:, None] * 384 + n[None, :]
    a = tl.load(Z + p).to(tl.float32)
    b = tl.load(Z + p + 128).to(tl.float32)
    c = tl.load(Z + p + 256).to(tl.float32)
    peak = tl.max(tl.maximum(tl.abs(a), tl.maximum(tl.abs(b), tl.abs(c))), 1)
    s = _discrete(peak, MODE)
    tl.store(Scale + row, s)
    tl.store(Y + p, _encode(a, peak[:, None], s[:, None], LUT, MODE))
    tl.store(Y + p + 128, _encode(b, peak[:, None], s[:, None], LUT, MODE))
    tl.store(Y + p + 256, _encode(c, peak[:, None], s[:, None], LUT, MODE))


@triton.jit
def _silu_lut(Q):
    # Sign/exponent/mantissa indexing preserves the value before up multiplication.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = i.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(Q + i, x * tl.sigmoid(x))


@triton.jit
def _eval(X, Y, Q, LUT: tl.constexpr):
    r = tl.program_id(0) // 3
    col = (tl.program_id(0) % 3) * 128 + tl.arange(0, 128)
    g = tl.load(X + r * 768 + col)
    u = tl.load(X + r * 768 + col + 384).to(tl.float32)
    if LUT:
        z = tl.load(Q + g.to(tl.uint16, bitcast=True).to(tl.int32))
    else:
        t = g.to(tl.float32)
        z = t * tl.sigmoid(t)
    tl.store(Y + r * 384 + col, z * u)


def sigmoid_table(dev):
    r = torch.empty(65536, device=dev, dtype=torch.float32)
    _silu_lut[(256,)](r, num_warps=1, enable_fp_fusion=False)
    return r


def apply(g, t, lookup):
    z = torch.empty((65536, 384), device=g.device, dtype=g.dtype)
    _eval[(65536 * 3,)](g, z, t, lookup, num_warps=1, enable_fp_fusion=False)
    return z


def quant(z, lut, mode, bm=2):
    y = torch.empty_like(z, dtype=torch.int8)
    s = torch.empty(len(z), device=z.device, dtype=torch.float32)
    _row_quant[(len(z) // bm,)](
        z, s, y, lut, mode, bm, num_warps=bm, enable_fp_fusion=False
    )
    return y, s


def torch_ref(z, mode):
    peak = z.float().abs().amax(1)
    s = peak * (1.0 / 127.0)
    if mode in (1, 2):
        # Rebuild the exponent from float32 bits. Mode 2 rounds the mantissa
        # at 1.5, the arithmetic mid-point of adjacent powers of two.
        off = 0x7FFFFF if mode == 1 else 0x400000
        s = ((s.view(torch.int32) + off) & 0x7F800000).view(torch.float32)
    if mode == 3:
        s = s.bfloat16().float()
    if mode == 4:
        s = peak * (1.0 / 128.0)
    if mode == 5:
        s = ((s.view(torch.int32) + 0x4000) & 0x7FFF8000).view(torch.float32)
    den = s[:, None].masked_fill(s[:, None] <= 0, 1.0)
    ratio = z * den.reciprocal() if mode == 7 else z / den
    return ratio.round().clamp(-127, 127).to(torch.int8), s


@triton.jit
def _encode_pair(a, b, s, p, lut, mode: tl.constexpr):
    x = _encode(a, p, s, lut, mode).to(tl.uint8).to(tl.uint16)
    y = _encode(b, p, s, lut, mode).to(tl.uint8).to(tl.uint16)
    return (x | (y << 8)).to(tl.uint16)


@triton.jit
def _packed_scales(Z, Y, Scale, LUT, MODE: tl.constexpr, BM: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.arange(0, 64)
    i = r[:, None] * 192 + n[None, :]
    p = Z.to(tl.pointer_type(tl.uint32)) + i
    a, b = _two_bf16(p)
    c, d = _two_bf16(p + 64)
    e, f = _two_bf16(p + 128)
    t = tl.maximum(tl.abs(a), tl.abs(b))
    u = tl.maximum(tl.abs(c), tl.abs(d))
    v = tl.maximum(tl.abs(e), tl.abs(f))
    peak = tl.max(tl.maximum(t, tl.maximum(u, v)), 1)
    s = _discrete(peak, MODE)
    out = Y.to(tl.pointer_type(tl.uint16)) + i
    tl.store(
        out,
        _encode_pair(a, b, s[:, None], peak[:, None], LUT, MODE),
        cache_modifier=".cg",
    )
    tl.store(
        out + 64,
        _encode_pair(c, d, s[:, None], peak[:, None], LUT, MODE),
        cache_modifier=".cg",
    )
    tl.store(
        out + 128,
        _encode_pair(e, f, s[:, None], peak[:, None], LUT, MODE),
        cache_modifier=".cg",
    )
    tl.store(Scale + r[:, None] + n[None, :], s[:, None], n[None, :] == 0)


def packed_quant(z, lut, mode, bm=2):
    y = torch.empty_like(z, dtype=torch.int8)
    s = torch.empty(len(z), device=z.device, dtype=torch.float32)
    _packed_scales[(len(z) // bm,)](
        z, y, s, lut, mode, bm, num_warps=bm, enable_fp_fusion=False
    )
    return y, s
