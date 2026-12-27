"""Exploratory FP32 atomic fan-in. Only for a separate accuracy/traffic diagnostic.

The 256 MiB BF16 routed result is replaced by one or several FP32 per-token
sums. This does not preserve the eight-term FMA order. No vLLM registration.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter(
    X,
    W,
    S,
    SW,
    Dest,
    Wt,
    Y,
    expert,
    low,
    end,
    n,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    POST: tl.constexpr,
):
    start = tl.minimum(low, 65536 - M)
    a = tl.make_block_ptr(X, (65536, 384), (384, 1), (start, 0), (M, K), (1, 0))
    b = tl.make_block_ptr(
        W + expert * 2048 * 384, (384, 2048), (1, 384), (0, n), (K, N), (0, 1)
    )
    r = start + tl.arange(0, M)
    mask = (r >= low) & (r < end)
    c = n + tl.arange(0, N)
    ws = tl.load(SW + expert * 2048 + c)
    if not POST:
        route = tl.load(Dest + r).to(tl.int32)
        wt = tl.load(Wt + route)
        sx = tl.load(S + r)
    acc = tl.full((M, N), 0, tl.int32)
    for _ in range(384 // K):
        acc = tl.dot(tl.load(a), tl.load(b), acc, out_dtype=tl.int32)
        a = tl.advance(a, (0, K))
        b = tl.advance(b, (K, 0))
    if POST:
        route = tl.load(Dest + r).to(tl.int32)
        wt = tl.load(Wt + route)
        sx = tl.load(S + r)
    proj = (
        acc.to(tl.float32) * sx[:, None].to(tl.float32) * ws[None, :].to(tl.float32)
    ).to(tl.bfloat16)
    if SPLITS == 8:
        tl.store(Y + route[:, None] * 2048 + c[None, :], proj, mask[:, None])
    else:
        target = (route % SPLITS) * 8192 + route // 8
        val = proj.to(tl.float32) * wt[:, None]
        tl.atomic_add(
            Y + target[:, None] * 2048 + c[None, :], val, mask[:, None], sem="relaxed"
        )


@triton.jit
def _fan_in(
    X,
    W,
    S,
    SW,
    Dest,
    Wt,
    Y,
    Ends,
    Tiles,
    Owners,
    M: tl.constexpr,
    N: tl.constexpr,
    SPLITS: tl.constexpr,
    POST: tl.constexpr,
    COLUMN_FIRST: tl.constexpr,
):
    p = tl.program_id(0)
    if COLUMN_FIRST:
        tile = p % 383
        n = (p // 383) * N
    else:
        tile = p // (2048 // N)
        n = (p % (2048 // N)) * N
    e = tl.load(Owners + tile)
    if e < 128:
        left = tl.load(Ends + e - 1, e > 0, 0)
        end = tl.load(Ends + e)
        offset = tl.load(Tiles + e - 1, e > 0, 0)
        low = left + (tile - offset) * M
        if end - low <= M // 2:
            _scatter(
                X, W, S, SW, Dest, Wt, Y, e, low, end, n, M // 2, N, 64, SPLITS, POST
            )
        else:
            _scatter(X, W, S, SW, Dest, Wt, Y, e, low, end, n, M, N, 64, SPLITS, POST)


def apply(
    c,
    q,
    s,
    plan,
    splits=1,
    post=True,
    n=256,
    column_first=False,
    warps=16,
    stages=2,
    res=None,
    clear=None,
):
    if splits == 8:
        y = torch.empty((65536, 2048), device=q.device, dtype=torch.bfloat16)
    else:
        y = (
            clear
            if clear is not None
            else torch.zeros((splits, 8192, 2048), device=q.device, dtype=torch.float32)
        )
    op = _fan_in[(383 * (2048 // n),)](
        q,
        c.w2_weight,
        s,
        c.w2_weight_scale,
        c.routes,
        c.weights,
        y,
        *plan,
        256,
        n,
        splits,
        post,
        column_first,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    if res is not None:
        res.update(regs=op.n_regs, spills=op.n_spills, shared=op.metadata.shared)
    return y
