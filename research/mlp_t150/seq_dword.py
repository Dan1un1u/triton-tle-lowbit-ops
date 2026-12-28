"""E2M7/32 exact wire format. Change only the physical transactions.

Bits 1,2,4 select explicit 32-bit writes of value, exponent, and base planes.
Bit 8 pairs two input BF16 values before reduction. Addressing stays identical.
"""

import torch
import triton
import triton.language as tl
import seq_contiguous as cc
import seq_interleave as si
import mlp_kernels as mk
from tp_precision import _zip


@triton.jit
def _word4(values, M: tl.constexpr, N: tl.constexpr):
    return _zip(_zip(values, M, N, 8), M, N // 2, 16).to(tl.uint32)


@triton.jit
def _send(
    T, W, P, Y, job, begin, WIDTH: tl.constexpr, R: tl.constexpr, KIND: tl.constexpr
):
    if KIND == 0:
        cc._put(T, W, P, Y, job, begin, WIDTH, R, 2)
    else:
        idx = job * R + tl.arange(0, R)
        token = idx // (WIDTH // 32)
        group = begin // 32 + idx % (WIDTH // 32) + token * 64
        emit = begin * 128 + idx
        loc = group[:, None] * 32 + tl.arange(0, 32)[None, :]
        if KIND >= 8:
            t = T.to(tl.pointer_type(tl.uint32))
            ptr = (group + 448 * token)[:, None] * 16 + tl.arange(0, 16)[None, :]
            lanes = tl.full((R, 16), 0.0, tl.float32)
            h = tl.full((R, 16), 0.0, tl.float32)
            for slot in tl.static_range(8):
                x, y = mk._two_bf16(t + ptr + 1024 * slot)
                w = tl.load(W + 8 * token + slot)
                lanes = x * w[:, None] + lanes
                h = y * w[:, None] + h
            value = tl.reshape(tl.join(lanes, h), (R, 32)).to(tl.bfloat16)
        else:
            acc = tl.full((R, 32), 0.0, tl.float32)
            off = loc + 14336 * token[:, None]
            for slot in tl.static_range(8):
                v = tl.load(T + off + 2048 * slot).to(tl.float32)
                w = tl.load(W + 8 * token + slot)
                acc = v * w[:, None] + acc
            value = acc.to(tl.bfloat16)

        a = tl.abs(value.to(tl.float32))
        d = tl.maximum(8, (tl.max(a, 1).to(tl.int32, bitcast=True) >> 23) - 2)
        f = (d << 23).to(tl.float32, bitcast=True)
        sub = a < f[:, None]
        bias = tl.where(sub, f[:, None], 0.0)
        aligned = (a + bias).to(tl.bfloat16)
        raw = aligned.to(tl.uint16, bitcast=True).to(tl.int32)
        exp = (raw >> 7) - d[:, None] + tl.where(sub, 0, 1)
        sign = (value.to(tl.uint16, bitcast=True).to(tl.int32) >> 8) & 128
        lo = sign | (raw & 127)
        words = P.to(tl.pointer_type(tl.uint32))
        tx = P.to(tl.pointer_type(tl.uint8))
        if KIND & 1:
            j = emit[:, None] * 8 + tl.arange(0, 8)[None, :]
            tl.store(words + j, _word4(lo, R, 32))
        else:
            ix = emit[:, None] * 32 + tl.arange(0, 32)[None, :]
            tl.store(tx + ix, lo.to(tl.uint8))
        bits = _zip(_zip(exp, R, 32, 2), R, 16, 4)
        if KIND & 2:
            u = emit[:, None] * 2 + tl.arange(0, 2)[None, :]
            tl.store(words + 2097152 + u, _word4(bits, R, 8))
        else:
            k = emit[:, None] * 8 + tl.arange(0, 8)[None, :]
            tl.store(tx + 8388608 + k, bits.to(tl.uint8))
        if KIND & 4:
            base = begin * 32 + job * (R // 4)
            scale = _word4(tl.reshape(d, (R // 4, 4)), R // 4, 4)
            tl.store(
                words + 2621440 + base + tl.arange(0, R // 4),
                tl.reshape(scale, (R // 4,)),
            )
        else:
            tl.store(tx + 10485760 + emit, d.to(tl.uint8))
        mag = aligned.to(tl.float32) - bias
        local = (mag.to(tl.int32, bitcast=True) | (sign << 24)).to(
            tl.float32, bitcast=True
        )
        tl.store(Y + loc, local)


@triton.jit
def _interleave_words(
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
    NEXT: tl.constexpr,
    G: tl.constexpr,
    FMT: tl.constexpr,
    WALK: tl.constexpr,
    MATH: tl.constexpr,
):
    pid = tl.program_id(0)
    TX: tl.constexpr = PREV // G
    MAC: tl.constexpr = 3 * (NEXT // 256)
    k = pid // (TX + MAC)
    lane = pid % (TX + MAC)
    if lane < TX:
        job = k * TX + lane
        _send(T, W, P, Y, job, start, PREV, G, FMT)
    else:
        j = k * MAC + lane - TX
        if WALK == 1:
            j = (j % 128) * MAC + j // 128
        if WALK == 2:
            j = 128 * MAC - 1 - j
        si._col(X, A, B, S, D, R, T, Ends, Tiles, Lookup, j, start + PREV, NEXT, MATH)


@triton.jit
def _last_words(T, W, P, Y, COLS: tl.constexpr, G: tl.constexpr, FMT: tl.constexpr):
    _send(T, W, P, Y, tl.program_id(0), 2048 - COLS, COLS, G, FMT)


def run(pair, args, w, spec, info=None, retain=False):
    mode, tail, width, g, drain = spec
    assert 0 <= mode < 16 and 0 <= tail < 16
    assert width in (1024, 1280, 1536, 1792) and g in (64, 128, 256)
    assert drain in (8, 16, 32, 64) and w.numel() == 32768 and w.is_contiguous()
    assert (
        w.dtype == torch.float32 and pair.words >= 8388608 and args[-1].numel() == 383
    )
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    t = torch.empty((32768, 2048), device=args[0].device, dtype=torch.bfloat16)
    out = torch.empty((8192, 2048), device=t.device, dtype=t.dtype)
    mat = (*args[:6], t, *args[6:])
    send = w, peer, out.chunk(2)[pair.rank]
    opt = dict(num_warps=8, num_stages=2, enable_fp_fusion=False)
    a = si._piece[(384 * (width // 256),)](*mat, 0, width, 4, **opt)
    nt = 128 * (width // g + 3 * ((2048 - width) // 256))
    b = _interleave_words[(nt,)](
        *mat, *send, 0, width, 2048 - width, g, mode, 0, 4, **opt
    )
    c = _last_words[(128 * (2048 - width) // drain,)](
        t, *send, 2048 - width, drain, tail, num_warps=4, enable_fp_fusion=False
    )
    pair.fence()
    d = cc._strip_load[(8192,)](
        own, out.chunk(2)[1 - pair.rank], width, False, num_warps=4
    )
    if info is not None:
        for j, r in zip(("lead", "mixed", "tail", "recv"), (a, b, c, d)):
            info[j] = dict(reg=r.n_regs, shared=r.metadata.shared, spill=r.n_spills)
    return (out, t) if retain else out
