"""Measure setup for partial Gate mirroring independently of the matrix code."""

import triton
import triton.language as tl
import torch


@triton.jit
def _mixed_rows(
    X,
    S,
    Ids,
    Inv,
    Inbox,
    Plan,
    EC,
    ES,
    BIAS: tl.constexpr,
    L: tl.constexpr,
    ZIP: tl.constexpr,
):
    p = tl.program_id(0)
    if ZIP:
        # L = 32, 64 or 128. Spread the cost of gathering peer-owned suffixes.
        n = p // (L + 32)
        lane = p % (L + 32)
        self_task = lane < 32
        own = n * 32 + lane
        e = n
        other = lane - 32
    else:
        self_task = p < 4096
        own = p
        e = (p - 4096) // L
        other = (p - 4096) % L
    k = tl.arange(0, 512)
    if self_task:
        x = tl.load(X + (own + BIAS) * 512 + k)
        s = tl.load(S + own + BIAS)
        for j in tl.static_range(8):
            group = tl.load(Ids + own * 8 + j)
            dest = tl.load(Inv + own * 8 + j) + tl.load(Plan + group)
            tl.store(EC + dest * 512 + k, x)
            tl.store(ES + dest, s)
    else:
        total = tl.load(Plan + 640 + e)
        if other < total:
            first = (
                tl.load(Plan + e) + tl.load(Plan + 128 + e) + tl.load(Plan + 256 + e)
            )
            off = tl.load(Plan + 512 + e)
            route = Inbox.to(tl.pointer_type(tl.int32)) + 6291456
            for i in range(other, total, L):
                tok = tl.load(route + off + i) // 8 + (4096 - BIAS)
                x = tl.load(X + tok * 512 + k)
                s = tl.load(S + tok)
                tl.store(EC + (first + i) * 512 + k, x)
                tl.store(ES + first + i, s)


def apply(rank, codes, scales, ids, inv, plan, o, ec, es, setting):
    import owner_split as os

    kind, rows, lanes, warps = setting
    assert rank in (0, 1) and codes.is_contiguous() and scales.is_contiguous()
    x = codes.view(torch.int32)
    y = ec.view(torch.int32)
    if kind == 0:
        a, b = x.chunk(2)
        u, v = scales.chunk(2)
        z = os._own[(4096,)](
            (a, b)[rank], (u, v)[rank], ids, inv, plan, y, es, num_warps=1
        )
        op = os._extra[(128 * lanes,)](
            (b, a)[rank], (v, u)[rank], o, plan, y, es, rows, lanes, num_warps=warps
        )
        return z, op
    assert kind in (1, 2) and rows == 1
    op = _mixed_rows[(4096 + 128 * lanes,)](
        x,
        scales,
        ids,
        inv,
        o,
        plan,
        y,
        es,
        4096 * rank,
        lanes,
        kind == 2,
        num_warps=warps,
    )
    return op, op
