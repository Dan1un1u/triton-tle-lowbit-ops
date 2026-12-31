"""Linearly addressed cross-die stripes. Exact E2M7/32 format within each stripe.

Causal order is unchanged: first Down stripe, transfers of finished data mixed
with the next projection, last transfer, rank fence, then remote restoration.
LOCAL is a cost experiment that redirects all sends back to the sending die.
"""

import torch
import triton
import triton.language as tl
import seq_interleave as si
import seq_push
from tp_precision import _zip
from tp_float import _unshift, _store_exp


@triton.jit
def _put(
    T,
    W,
    P,
    Y,
    job,
    begin,
    WIDTH: tl.constexpr,
    R: tl.constexpr,
    FMT: tl.constexpr,
    TOKENS: tl.constexpr = 4096,
    E: tl.constexpr = 2,
):
    tl.static_assert(
        E == 2
        or (TOKENS == 8192 and (E == 3 or E == 4 or E == 8 or E == -4 or E == -3))
    )
    tl.static_assert(TOKENS == 4096 or (TOKENS == 8192 and FMT == 2))
    idx = job * R + tl.arange(0, R)
    token = idx // (WIDTH // 32)
    group = begin // 32 + idx % (WIDTH // 32) + token * 64
    idx32 = tl.arange(0, 32)
    loc = group[:, None] * 32 + idx32[None, :]
    off = loc + 14336 * token[:, None]
    if FMT == 0:
        h = P.to(tl.pointer_type(tl.uint8)) + 8388608
        si._reduce_send(T, W, h, P, Y, job, begin, WIDTH, R, True)
    else:
        acc = tl.full((R, 32), 0.0, tl.float32)
        for slot in tl.static_range(8):
            v = tl.load(T + off + 2048 * slot).to(tl.float32)
            w = tl.load(W + 8 * token + slot)
            acc = v * w[:, None] + acc
        val = acc.to(tl.bfloat16)
        if FMT == 1 or FMT == 3:
            emit = group
        else:
            emit = begin * (TOKENS // 32) + idx
        j = emit[:, None] * 32 + idx32[None, :]
        if FMT == 5 or E == 8:
            tl.store(P + j, val)
            tl.store(Y + loc, val)
        elif E < 0:
            # Negative E is the lossless arm. Codes [0, 2^width - 2] are
            # exact exponent distances. The highest code stores the raw
            # exponent in an address-indexed plane. No atomics or queue.
            WID: tl.constexpr = -E
            ESC: tl.constexpr = (1 << WID) - 1
            raw16 = val.to(tl.uint16, bitcast=True).to(tl.int32)
            sign_frac = ((raw16 >> 8) & 128) | (raw16 & 127)
            exponent = (raw16 >> 7) & 255
            peak = tl.max(exponent, 1)
            diff = peak[:, None] - exponent
            payload = P.to(tl.pointer_type(tl.uint8))
            tl.store(payload + j, sign_frac.to(tl.uint8))
            _store_exp(payload, emit, tl.minimum(diff, ESC), R, 32, WID)
            header = payload + 16777216 + WID * 2097152
            tl.store(header + emit, peak.to(tl.uint8))
            tl.store(header + 524288 + j, exponent.to(tl.uint8), diff >= ESC)
            tl.store(Y + loc, val)
        else:
            a = tl.abs(val.to(tl.float32))
            d = tl.maximum(
                8, (tl.max(a, 1).to(tl.int32, bitcast=True) >> 23) - ((1 << E) - 2)
            )
            f = (d << 23).to(tl.float32, bitcast=True)
            sub = a < f[:, None]
            bias = tl.where(sub, f[:, None], 0.0)
            aligned = (a + bias).to(tl.bfloat16)
            raw = aligned.to(tl.uint16, bitcast=True).to(tl.int32)
            exp = (raw >> 7) - d[:, None] + tl.where(sub, 0, 1)
            sign = (val.to(tl.uint16, bitcast=True).to(tl.int32) >> 8) & 128
            lo = sign | (raw & 127)
            tx = P.to(tl.pointer_type(tl.uint8))
            tl.store(tx + j, lo.to(tl.uint8))
            if E == 2:
                bits = _zip(_zip(exp, R, 32, 2), R, 16, 4)
                k = emit[:, None] * 8 + tl.arange(0, 8)[None, :]
                tl.store(tx + TOKENS * 2048 + k, bits.to(tl.uint8))
            else:
                _store_exp(tx, emit, exp, R, 32, E)
            tl.store(tx + TOKENS * (2048 + E * 256) + emit, d.to(tl.uint8))
            if FMT == 1 or FMT == 2:
                # At the boundary a subnormal can round up to the first normal.
                # Both sides give exactly f. Preserve the sign of negative zero.
                mag = aligned.to(tl.float32) - bias
                local = (mag.to(tl.int32, bitcast=True) | (sign << 24)).to(
                    tl.float32, bitcast=True
                )
            else:
                local = _unshift(lo, exp, d)
            tl.store(Y + loc, local)


@triton.jit
def _strip_tx(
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
        _put(T, W, P, Y, job, start, PREV, G, FMT)
    else:
        j = k * MAC + lane - TX
        if WALK == 1:
            j = (j % 128) * MAC + j // 128
        if WALK == 2:
            j = 128 * MAC - 1 - j
        si._col(X, A, B, S, D, R, T, Ends, Tiles, Lookup, j, start + PREV, NEXT, MATH)


@triton.jit
def _strip_tail(T, W, P, Y, COLS: tl.constexpr, G: tl.constexpr, FMT: tl.constexpr):
    _put(T, W, P, Y, tl.program_id(0), 2048 - COLS, COLS, G, FMT)


@triton.jit
def _strip_load(B, Y, COLS: tl.constexpr, PLAIN: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    j = row - 128 * COLS
    d0 = (row // (COLS // 32)) * 64 + row % (COLS // 32)
    d1 = (j // ((2048 - COLS) // 32)) * 64 + (COLS // 32) + j % ((2048 - COLS) // 32)
    dst = tl.where(j < 0, d0, d1)
    n = tl.arange(0, 32)
    src = row[:, None] * 32 + n[None, :]
    loc = dst[:, None] * 32 + n[None, :]
    if PLAIN:
        z = tl.load(B + src)
    else:
        p = B.to(tl.pointer_type(tl.uint8))
        lo = tl.load(p + src).to(tl.int32)
        bits = tl.load(p + 8388608 + row[:, None] * 8 + tl.arange(0, 8)[None, :]).to(
            tl.int32
        )
        hi = tl.reshape(tl.join(bits & 15, bits >> 4), (32, 16))
        exp = tl.reshape(tl.join(hi & 3, hi >> 2), (32, 32))
        d = tl.load(p + 10485760 + row).to(tl.int32)
        z = _unshift(lo, exp, d)
    tl.store(Y + loc, z)


def run(pair, args, w, config, retain=False, info=None, math=4, floor=0):
    width, g, drain, fmt, walk, loopback = config
    assert width in (512, 768, 1024, 1280, 1536, 1792)
    assert fmt in range(6) and walk in (0, 1, 2) and loopback in (0, 1)
    assert g in (64, 128, 256) and drain in (8, 16, 32, 64)
    assert w.dtype == torch.float32 and w.numel() == 32768 and w.is_contiguous()
    assert pair.words >= 8388608 and args[-1].numel() == 383
    assert math in (4, 5, 6, 7)
    if math in (6, 7):
        from seq_precision import rescale

        args, w = rescale(args, w, floor)
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    x = args[0]
    out = torch.empty((8192, 2048), device=x.device, dtype=torch.bfloat16)
    t = torch.empty(
        (32768, 2048),
        device=x.device,
        dtype=torch.float16 if math in (6, 7) else out.dtype,
    )
    local = out.chunk(2)[pair.rank]
    remote = out.chunk(2)[1 - pair.rank]
    mat = (*args[:6], t, *args[6:])
    dest = own if loopback else peer
    send = w, dest, local
    opt = dict(num_warps=8, num_stages=2, enable_fp_fusion=False)
    a = si._piece[(384 * (width // 256),)](*mat, 0, width, math, **opt)
    tasks = 128 * (width // g + 3 * ((2048 - width) // 256))
    b = _strip_tx[(tasks,)](
        *mat, *send, 0, width, 2048 - width, g, fmt, walk, math, **opt
    )
    c = _strip_tail[(128 * (2048 - width) // drain,)](
        t, *send, 2048 - width, drain, fmt, num_warps=4, enable_fp_fusion=False
    )
    pair.fence()
    if fmt in (2, 4, 5):
        d = _strip_load[(8192,)](own, remote, width, fmt == 5, num_warps=4)
    else:
        d = seq_push._inflate_one[(8192,)](own, remote, remote, 32, 0, num_warps=4)
    if info is not None:
        for k, f in zip(("first", "mixed", "end", "read"), (a, b, c, d)):
            info[k] = dict(reg=f.n_regs, spill=f.n_spills, shared=f.metadata.shared)
    return (out, t) if retain else out
