"""Experimental TP=2 compression after local BF16 reduction. Opt-in only.

A fixed-width route-group representation retains signs and the exact 7 BF16
fraction bits, sharing one high exponent over a neighboring group. A second
contract uses per-group symmetric INT8. Neither is used in the exact arm.
"""

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from portable.swiglu import _swiglu_codes
from triton.language.extra.corex import libdevice

TOTAL = 8192 * 2048


@triton.jit
def _local(X, W, p, R: tl.constexpr, B: tl.constexpr, REDUCE: tl.constexpr):
    if REDUCE:
        token = tl.program_id(0) // (2048 // (R * B))
        offs = token * 14336 + p
        acc = tl.full((R, B), 0.0, tl.float32)
        for t in tl.static_range(8):
            v = tl.load(X + offs + t * 2048).to(tl.float32)
            w = tl.load(W + token * 8 + t)
            acc = v * w + acc
        return acc.to(tl.bfloat16)
    else:
        return tl.load(X + p)


@triton.jit
def _compress(
    X, W, T, R: tl.constexpr, B: tl.constexpr, F: tl.constexpr, REDUCE: tl.constexpr
):
    # One program never crosses a token boundary.
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * B + tl.arange(0, B)[None, :]
    u = _local(X, W, i, R, B, REDUCE)
    peak = tl.max(tl.abs(u.to(tl.float32)), 1)
    if F == 8 or F == 9:
        s = peak * (1.0 / 127.0)
        code = _swiglu_codes(u.to(tl.float32), s[:, None])
        tl.store(T + i, code.to(tl.uint8))
        if F == 8:
            tl.store((T + 16777216).to(tl.pointer_type(tl.float32)) + row, s)
        else:
            tl.store((T + 16777216).to(tl.pointer_type(tl.bfloat16)) + row, peak)
    elif F == 12:
        elem = u.to(tl.uint16, bitcast=True)
        signfrac = ((elem >> 8) & 0x80) | (elem & 127)
        e = ((elem >> 7) & 255).to(tl.int32)
        high = peak.to(tl.int32, bitcast=True) >> 23
        nibble = tl.where(e > 0, tl.minimum(high[:, None] - e, 15), 15)
        lo, hi = tl.split(tl.reshape(nibble, (R, B // 2, 2)))
        j = row[:, None] * (B // 2) + tl.arange(0, B // 2)[None, :]
        tl.store(T + i, signfrac.to(tl.uint8))
        tl.store(T + 16777216 + j, (lo | (hi << 4)).to(tl.uint8))
        tl.store(T + 25165824 + row, high.to(tl.uint8))


@triton.jit
def _read(
    T, row, i, R: tl.constexpr, B: tl.constexpr, F: tl.constexpr, DELAY: tl.constexpr
):
    data = tl.load(T + i)
    if F == 8 or F == 9:
        if F == 8:
            s = tl.load((T + 16777216).to(tl.pointer_type(tl.float32)) + row)
        else:
            s = tl.load((T + 16777216).to(tl.pointer_type(tl.bfloat16)) + row).to(
                tl.float32
            )
            if not DELAY:
                s = s * (1.0 / 127.0)
        return libdevice.mul_rn(
            data.to(tl.int8).to(tl.float32), tl.broadcast_to(s[:, None], R, B)
        )
    else:
        offs = row[:, None] * (B // 2) + tl.arange(0, B // 2)[None, :]
        packed = tl.load(T + 16777216 + offs)
        d = tl.reshape(tl.join(packed & 15, packed >> 4), (R, B)).to(tl.int32)
        high = tl.load(T + 25165824 + row).to(tl.int32)
        v = data.to(tl.int32)
        bits = ((v & 128) << 24) | ((high[:, None] - d) << 23) | ((v & 127) << 16)
        return tl.where(d == 15, 0.0, bits.to(tl.float32, bitcast=True))


@triton.jit
def _restore(
    T,
    Out,
    R: tl.constexpr,
    B: tl.constexpr,
    F: tl.constexpr,
    STEP: tl.constexpr,
    DELAY: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * B + tl.arange(0, B)[None, :]
    a = _read(T, row, i, R, B, F, DELAY)
    b = _read(T + STEP, row, i, R, B, F, DELAY)
    if F == 9 and DELAY:
        tl.store(Out + i, (a + b) * (1.0 / 127.0))
    else:
        tl.store(Out + i, a + b)


def wire(bits, group):
    assert bits in (8, 9, 12) and group in (4, 8, 16, 32, 64, 128, 256, 512, 1024)
    if bits == 9:
        return TOTAL + 2 * (TOTAL // group)
    return TOTAL * bits // 8 + TOTAL // group * (4 if bits == 8 else 1)


def encode(x, w, bits, group, block=512, warps=4, reduce=True):
    assert 2048 % block == 0 and block % group == 0
    assert (
        x.numel() == TOTAL * (8 if reduce else 1)
        and x.is_contiguous()
        and x.dtype == torch.bfloat16
    )
    assert w.dtype == torch.float32 and w.is_contiguous()
    t = torch.empty(wire(bits, group), dtype=torch.uint8, device=x.device)
    _compress[(TOTAL // block,)](
        x,
        w,
        t,
        block // group,
        group,
        bits,
        reduce,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return t


def restore(t, bits, group, block=1024, warps=4, delay=True):
    assert t.numel() == 2 * wire(bits, group) and block % group == 0
    out = torch.empty((8192, 2048), device=t.device, dtype=torch.bfloat16)
    _restore[(TOTAL // block,)](
        t,
        out,
        block // group,
        group,
        bits,
        t.numel() // 2,
        delay,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return out


def apply(y, w, bits, group, block=512, warps=4, exchange=None):
    data = encode(y, w, bits, group, block, warps)
    if exchange is None:
        both = torch.empty(2 * data.numel(), device=y.device, dtype=data.dtype)
        dist.all_gather_into_tensor(both, data)
    else:
        both = exchange(data)
    return restore(both, bits, group)


@triton.jit
def _allreduce_decode(
    Own,
    Total,
    Out,
    R: tl.constexpr,
    B: tl.constexpr,
    F: tl.constexpr,
    DELAY: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * B + tl.arange(0, B)[None, :]
    # FlagCX SUM on uint8 is per-byte. With exactly two participants the
    # other codeword is recovered using byte subtraction, before either
    # side is mapped to floating point. No assumption about common scales.
    a = tl.load(Own + i)
    b = (tl.load(Total + i).to(tl.int32) - a.to(tl.int32)).to(tl.uint8)
    if F == 9:
        x = tl.load((Own + 16777216).to(tl.pointer_type(tl.uint16)) + row).to(tl.int32)
        y = tl.load((Total + 16777216).to(tl.pointer_type(tl.uint16)) + row).to(
            tl.int32
        )
        z = ((y - x) & 255) | (((y & 65280) - (x & 65280)) & 65280)
        # BF16 peaks times signed INT8 codes have at most 15 significant
        # bits in range. This keeps both orders identical even with contraction.
        s0 = (x << 16).to(tl.float32, bitcast=True)
        s1 = (z << 16).to(tl.float32, bitcast=True)
        if not DELAY:
            s0 = s0 * (1.0 / 127.0)
            s1 = s1 * (1.0 / 127.0)
        c0 = libdevice.mul_rn(
            a.to(tl.int8).to(tl.float32), tl.broadcast_to(s0[:, None], R, B)
        )
        c1 = libdevice.mul_rn(
            b.to(tl.int8).to(tl.float32), tl.broadcast_to(s1[:, None], R, B)
        )
    else:
        j = row[:, None] * (B // 2) + tl.arange(0, B // 2)[None, :]
        pack0 = tl.load(Own + 16777216 + j)
        pack1 = (tl.load(Total + 16777216 + j).to(tl.int32) - pack0.to(tl.int32)).to(
            tl.uint8
        )
        d0 = tl.reshape(tl.join(pack0 & 15, pack0 >> 4), (R, B)).to(tl.int32)
        d1 = tl.reshape(tl.join(pack1 & 15, pack1 >> 4), (R, B)).to(tl.int32)
        h0 = tl.load(Own + 25165824 + row).to(tl.int32)
        h1 = (tl.load(Total + 25165824 + row).to(tl.int32) - h0) & 255
        m = a.to(tl.int32)
        n = b.to(tl.int32)
        u0 = ((m & 128) << 24) | ((h0[:, None] - d0) << 23) | ((m & 127) << 16)
        u1 = ((n & 128) << 24) | ((h1[:, None] - d1) << 23) | ((n & 127) << 16)
        c0 = tl.where(d0 == 15, 0.0, u0.to(tl.float32, bitcast=True))
        c1 = tl.where(d1 == 15, 0.0, u1.to(tl.float32, bitcast=True))
    if F == 9 and DELAY:
        tl.store(Out + i, (c0 + c1) * (1.0 / 127.0))
    else:
        tl.store(Out + i, c0 + c1)


def unpack_sum(own, total, bits, group, block=1024, warps=4, delay=True):
    assert own.is_contiguous() and total.is_contiguous() and total.shape == own.shape
    assert own.dtype == total.dtype == torch.uint8 and bits in (9, 12)
    assert own.numel() == wire(bits, group) and block % group == 0
    output = torch.empty((8192, 2048), device=own.device, dtype=torch.bfloat16)
    _allreduce_decode[(TOTAL // block,)](
        own,
        total,
        output,
        block // group,
        group,
        bits,
        delay,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return output


def compressed_sum(y, w, bits, group, collective, block=512, warps=4):
    own = encode(y, w, bits, group, block, warps)
    summed = collective(own)
    if summed.data_ptr() == own.data_ptr():
        raise ValueError("a non-destructive TP sum is required")
    return unpack_sum(own, summed, bits, group)


def check_bytes(rank, device, collective):
    assert rank in (0, 1)
    a = torch.arange(65536, device=device, dtype=torch.int32)
    x = (a >> 8).byte() if rank == 0 else a.byte()
    other = collective(x)
    if other.data_ptr() == x.data_ptr() or not torch.equal(
        other, (a + (a >> 8)).byte()
    ):
        raise ArithmeticError("unexpected byte reduction instead of modulo SUM")
