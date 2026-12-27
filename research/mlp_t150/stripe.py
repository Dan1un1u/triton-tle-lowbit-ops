"""Vary only the physical Down buffer. Output is always the original transport."""

import torch
import triton
import triton.language as tl
from down_store import _writeback
import tp_float as fp


@triton.jit
def _stripe_down(
    X,
    W,
    S,
    SW,
    R,
    Out,
    Ends,
    Tiles,
    Owners,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIPE: tl.constexpr,
    STYLE: tl.constexpr,
    ORDER: tl.constexpr,
    LATE: tl.constexpr,
    STREAM: tl.constexpr,
):
    pid = tl.program_id(0)
    if ORDER == 1:
        tile = pid % (65536 // M + 127)
        n = pid // (65536 // M + 127) * N
    else:
        tile = pid // (2048 // N)
        if ORDER == 0:
            n = pid % (2048 // N) * N
        elif ORDER == 2:
            n = ((pid + tile) % (2048 // N)) * N
        else:
            n = ((pid ^ tile) % (2048 // N)) * N
    expert = tl.load(Owners + tile)
    if expert < 128:
        left = tl.load(Ends + expert - 1, expert > 0, 0)
        end = tl.load(Ends + expert)
        offset = tl.load(Tiles + expert - 1, expert > 0, 0)
        low = left + (tile - offset) * M
        if end - low <= M // 2:
            _writeback(
                X,
                W,
                S,
                SW,
                R,
                Out,
                expert,
                low,
                end,
                n,
                M // 2,
                N,
                K,
                not LATE,
                False,
                STREAM,
                1,
                False,
                STRIPE,
                STYLE,
            )
        else:
            _writeback(
                X,
                W,
                S,
                SW,
                R,
                Out,
                expert,
                low,
                end,
                n,
                M,
                N,
                K,
                not LATE,
                False,
                STREAM,
                1,
                False,
                STRIPE,
                STYLE,
            )


@triton.jit
def _stripe_shrink(
    X,
    W,
    Inv,
    T,
    R: tl.constexpr,
    G: tl.constexpr,
    STRIPE: tl.constexpr,
    STYLE: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    token = tl.program_id(0) // (2048 // (R * G))
    i = row[:, None] * G + tl.arange(0, G)[None, :]
    # b may span several stripes. The common aligned case has one slot per CTA.
    if R * G <= STRIPE:
        slot = (tl.program_id(0) // (STRIPE // (R * G))) % (2048 // STRIPE)
    else:
        slot = (i // STRIPE) % (2048 // STRIPE)
    col = i % STRIPE
    acc = tl.full((R, G), 0.0, tl.float32)
    for j in tl.static_range(8):
        dst = token * 8 + j
        if STYLE == 0 or STYLE == 6:
            line = slot * 65536 + dst
        elif STYLE == 1:
            line = token * (16384 // STRIPE) + slot * 8 + j
        elif STYLE == 2:
            line = dst * (2048 // STRIPE) + (slot ^ (j % (2048 // STRIPE)))
        elif STYLE == 3:
            line = slot * 65536 + tl.load(Inv + dst).to(tl.int32)
        elif STYLE == 4:
            line = slot * 65536 + j * 8192 + token
        else:
            line = slot * 65536 + token * 8 + (j ^ (token % 8))
        v = tl.load(X + line * STRIPE + col).to(tl.float32)
        w = tl.load(W + dst)
        acc = v * w + acc
    # Same E2M7/32 code as tp_float, independently byte checked against it.
    x = acc.to(tl.bfloat16)
    a = tl.abs(x.to(tl.float32))
    d = tl.maximum(8, (tl.max(a, 1).to(tl.int32, bitcast=True) >> 23) - 2)
    bias = (d << 23).to(tl.float32, bitcast=True)
    small = a < bias[:, None]
    aligned = (a + tl.where(small, bias[:, None], 0.0)).to(tl.bfloat16)
    bits = aligned.to(tl.uint16, bitcast=True).to(tl.int32)
    code_exp = (bits >> 7) - d[:, None] + tl.where(small, 0, 1)
    sign = (x.to(tl.uint16, bitcast=True) >> 8) & 128
    tl.store(T + i, (sign.to(tl.int32) | (bits & 127)).to(tl.uint8))
    tl.store(T + 20971520 + row, d.to(tl.uint8))
    fp._store_exp(T, row, code_exp, R, G, 2)


def project(c, q, s, r, plan, stripe, style, order=0, stream="", late=False, res=None):
    assert stripe in (256, 512, 1024, 2048) and style in range(7)
    y = torch.empty((65536, 2048), dtype=torch.bfloat16, device=q.device)
    op = _stripe_down[(383 * 8,)](
        q,
        c.w2_weight,
        s,
        c.w2_weight_scale,
        r,
        y,
        *plan,
        256,
        256,
        64,
        stripe,
        style,
        order,
        late,
        stream,
        num_warps=16,
        num_stages=2,
        enable_fp_fusion=False,
    )
    if res is not None:
        res["project"] = dict(
            regs=op.n_regs, spills=op.n_spills, shared=op.metadata.shared
        )
    return y


def encode(x, w, inv, stripe, style, block=512, warps=4, res=None):
    buf = torch.empty(fp.wire(2, 32), device=x.device, dtype=torch.uint8)
    op = _stripe_shrink[(16777216 // block,)](
        x,
        w,
        inv,
        buf,
        block // 32,
        32,
        stripe,
        style,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    if res is not None:
        res["encode"] = dict(
            regs=op.n_regs, spills=op.n_spills, shared=op.metadata.shared
        )
    return buf


def restore(y, inv, stripe, style):
    # Deliberately expressed with independent PyTorch reshape and permutation.
    slots = 2048 // stripe
    if style in (0, 3, 6):
        x = y.view(slots, 65536, stripe).transpose(0, 1).contiguous()
        if style == 3:
            x = x[inv.reshape(-1).long()]
    elif style == 1:
        x = y.view(8192, slots, 8, stripe).transpose(1, 2).contiguous()
    elif style == 2:
        r = torch.arange(65536, device=y.device)
        t = torch.arange(slots, device=y.device)
        x = y.view(65536, slots, stripe)[r[:, None], (r % slots)[:, None] ^ t[None, :]]
    elif style == 4:
        x = y.view(slots, 8, 8192, stripe).permute(2, 1, 0, 3).contiguous()
    else:
        r = torch.arange(8192, device=y.device)
        j = torch.arange(8, device=y.device)
        x = y.view(slots, 8192, 8, stripe)[
            :, r[:, None], (r % 8)[:, None] ^ j[None, :], :
        ].permute(1, 2, 0, 3)
    return x.reshape(65536, 2048)
