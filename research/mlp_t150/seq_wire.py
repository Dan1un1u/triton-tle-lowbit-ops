"""Payload study after *both* Down partitions and all eight experts are summed.

All formats use the same BF16 source and a final BF16 result on BOTH local
ranks. No arithmetic in the collective. All byte positions are deterministic.
CODE=0: symmetric integer per group with BF16 peak.
CODE=1 or 2: one or two relative exponent bits, M fractional bits and sign.
"""

import torch
import triton
import triton.language as tl

from portable.swiglu import _swiglu_codes
from tp_precision import _zip, _unzip
import tp_codec
import seq_shard


def size(e, m, g):
    assert (e, m) in ((0, 7), (1, 6), (2, 5), (1, 7), (2, 6), (2, 7))
    assert g in (8, 16, 32, 64, 128, 256, 512)
    return (e + m + 1) * 1048576 + (1 if e else 2) * 8388608 // g


@triton.jit
def _encode(
    X, W, T, R: tl.constexpr, G: tl.constexpr, E: tl.constexpr, M: tl.constexpr
):
    r = tl.program_id(0) * R + tl.arange(0, R)
    i = r[:, None] * G + tl.arange(0, G)[None, :]
    v = tp_codec._local(X, W, i, R, G, True)
    x = v.to(tl.float32)
    a = tl.abs(x)
    peak = tl.max(a, 1)
    if E == 0:
        q = _swiglu_codes(x, peak[:, None] * (1.0 / 127.0))
        tl.store(T + i, q.to(tl.uint8))
        tl.store((T + 8388608).to(tl.pointer_type(tl.bfloat16)) + r, peak)
    else:
        d = tl.maximum(8, (peak.to(tl.int32, bitcast=True) >> 23) - ((1 << E) - 2))
        bias = (d << 23).to(tl.float32, bitcast=True)
        sub = a < bias[:, None]
        aligned = a + tl.where(sub, bias[:, None], 0.0)
        raw = aligned.to(tl.int32, bitcast=True)
        # Round-to-even (including the carry out of a subnormal), then saturate.
        B: tl.constexpr = 23 - M
        nearest = (raw + ((1 << (B - 1)) - 1) + ((raw >> B) & 1)) >> B
        mag = tl.minimum(
            (1 << (E + M)) - 1, nearest - (d[:, None] << M) + tl.where(sub, 0, 1 << M)
        )
        sign = (v.to(tl.uint16, bitcast=True).to(tl.int32) >> 8) & 128
        tl.store(T + i, (sign | (mag & 127)).to(tl.uint8))
        tl.store(T + (E + M + 1) * 1048576 + r, d.to(tl.uint8))
        if E + M == 8:
            bits0 = _zip(mag >> 7, R, G, 1)
            bits1 = _zip(bits0, R, G // 2, 2)
            bits2 = _zip(bits1, R, G // 4, 4)
            j = r[:, None] * (G // 8) + tl.arange(0, G // 8)[None, :]
            tl.store(T + 8388608 + j, bits2.to(tl.uint8))
        elif E + M == 9:
            bits0 = _zip(mag >> 7, R, G, 2)
            bits1 = _zip(bits0, R, G // 2, 4)
            j = r[:, None] * (G // 4) + tl.arange(0, G // 4)[None, :]
            tl.store(T + 8388608 + j, bits1.to(tl.uint8))


@triton.jit
def _decode(
    T,
    Y,
    R: tl.constexpr,
    G: tl.constexpr,
    E: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    pid = tl.program_id(0)
    rank = pid // (8388608 // (R * G))
    r = pid % (8388608 // (R * G)) * R + tl.arange(0, R)
    i = r[:, None] * G + tl.arange(0, G)[None, :]
    base = T + rank * N
    u = tl.load(base + i)
    if E == 0:
        peak = tl.load((base + 8388608).to(tl.pointer_type(tl.bfloat16)) + r).to(
            tl.float32
        )
        x = u.to(tl.int8).to(tl.float32) * (peak[:, None] * (1.0 / 127.0))
    else:
        lo = u.to(tl.int32)
        d = tl.load(base + (E + M + 1) * 1048576 + r).to(tl.int32)
        if E + M == 8:
            j = r[:, None] * (G // 8) + tl.arange(0, G // 8)[None, :]
            bits = tl.load(base + 8388608 + j).to(tl.int32)
            h = _unzip(_unzip(_unzip(bits, R, G // 4, 4), R, G // 2, 2), R, G, 1)
            a = (lo & 127) | (h << 7)
        elif E + M == 9:
            j = r[:, None] * (G // 4) + tl.arange(0, G // 4)[None, :]
            bits = tl.load(base + 8388608 + j).to(tl.int32)
            h = _unzip(_unzip(bits, R, G // 2, 4), R, G, 2)
            a = (lo & 127) | (h << 7)
        else:
            a = lo & 127
        ex = a >> M
        delta = tl.maximum(ex - 1, 0)
        raw = ((d[:, None] + delta) << 23) | ((a & ((1 << M) - 1)) << (23 - M))
        bias = (d << 23).to(tl.float32, bitcast=True)
        z = raw.to(tl.float32, bitcast=True) - tl.where(ex == 0, bias[:, None], 0.0)
        x = (z.to(tl.int32, bitcast=True) | ((lo & 128) << 24)).to(
            tl.float32, bitcast=True
        )
    tl.store(Y + rank * 8388608 + i, x)


def send(y, w, spec, info=None, b=512):
    e, m, g = spec
    assert y.is_contiguous() and y.shape == (32768, 2048) and y.dtype == torch.bfloat16
    assert w.is_contiguous() and w.numel() == 32768 and w.dtype == torch.float32
    t = torch.empty(size(e, m, g), device=y.device, dtype=torch.uint8)
    op = _encode[(8388608 // b,)](
        y, w, t, b // g, g, e, m, num_warps=4, enable_fp_fusion=False
    )
    if info is not None:
        info["encode"] = [op.n_regs, op.metadata.shared, op.n_spills]
    return t


def receive(t, spec, info=None, b=1024):
    e, m, g = spec
    n = size(e, m, g)
    assert t.is_contiguous() and t.numel() == 2 * n and t.dtype == torch.uint8
    y = torch.empty((8192, 2048), device=t.device, dtype=torch.bfloat16)
    op = _decode[(16777216 // b,)](
        t, y, b // g, g, e, m, n, num_warps=4, enable_fp_fusion=False
    )
    if info is not None:
        info["decode"] = [op.n_regs, op.metadata.shared, op.n_spills]
    return y


def run(y, w, spec, group=None, info=None):
    return receive(seq_shard.gather(send(y, w, spec, info), group), spec, info)
