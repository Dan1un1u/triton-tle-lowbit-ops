"""Does the 256 MiB expert output need a packed or prefetched scatter epilogue?"""

import torch
import triton
import triton.language as tl
from qwen3_int8.int8_gemm import expert_row_tiles
from qwen3_int8 import t150_moe as tm


def split(counts, m):
    ends, tiles = expert_row_tiles(counts, block_m=m)
    cap = 65536 // m + 127
    ids = torch.empty((cap,), device=counts.device, dtype=torch.int32)
    tm._fill_tile_experts[(129,)](tiles, ids, 128, cap, num_warps=2)
    return ends, tiles, ids


@triton.jit
def _writeback(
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
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    EARLY: tl.constexpr,
    PACK: tl.constexpr,
    STREAM: tl.constexpr,
    UNROLL: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    STRIPE: tl.constexpr = 2048,
    STYLE: tl.constexpr = 0,
):
    start = tl.minimum(low, 65536 - M)
    a = tl.make_block_ptr(X, (65536, 384), (384, 1), (start, 0), (M, K), (1, 0))
    b = tl.make_block_ptr(
        W + expert * 2048 * 384, (384, 2048), (1, 384), (0, n), (K, N), (0, 1)
    )
    rows = start + tl.arange(0, M)
    active = (rows >= low) & (rows < end)
    ws = tl.load(SW + expert * 2048 + n + tl.arange(0, N)).to(tl.float32)
    if EARLY:
        dst = tl.load(R + rows).to(tl.int32)
        scale = tl.load(S + rows).to(tl.float32)
    acc = tl.full((M, N), 0, tl.int32)
    for i in range(384 // (K * UNROLL)):
        for j in tl.static_range(UNROLL):
            if WEIGHT_FIRST:
                w = tl.load(b)
                x = tl.load(a)
            else:
                x = tl.load(a)
                w = tl.load(b)
            acc = tl.dot(x, w, acc, out_dtype=tl.int32)
            a = tl.advance(a, (0, K))
            b = tl.advance(b, (K, 0))
    if not EARLY:
        dst = tl.load(R + rows).to(tl.int32)
        scale = tl.load(S + rows).to(tl.float32)
    out = (acc.to(tl.float32) * scale[:, None] * ws[None, :]).to(tl.bfloat16)
    if STRIPE < 2048 or STYLE != 0:
        # The projection computes identical columns for all physical addresses.
        # An experimental consumer reverses this permutation without a copy.
        tl.static_assert((STRIPE % N) == 0)
        slot = n // STRIPE
        if STYLE == 0:
            line = slot * 65536 + dst
        elif STYLE == 1:
            line = (dst // 8) * (16384 // STRIPE) + slot * 8 + dst % 8
        elif STYLE == 2:
            line = dst * (2048 // STRIPE) + (slot ^ (dst % (2048 // STRIPE)))
        elif STYLE == 3:
            line = slot * 65536 + rows
        elif STYLE == 6:
            line = dst
        elif STYLE == 4:
            line = slot * 65536 + (dst % 8) * 8192 + dst // 8
        else:
            line = slot * 65536 + (dst ^ ((dst // 8) % 8))
        base = Out + line[:, None] * STRIPE
        if STYLE == 6:
            shift = tl.multiple_of((n // STRIPE) * (65536 * STRIPE) + n % STRIPE, N)
            y = base + (shift + tl.arange(0, N))[None, :]
        else:
            y = base + ((n % STRIPE) + tl.arange(0, N))[None, :]
        tl.store(y, out, active[:, None], cache_modifier=STREAM)
    elif PACK:
        lo, hi = tl.split(tl.reshape(out, (M, N // 2, 2)))
        bits = lo.to(tl.uint16, bitcast=True).to(tl.uint32) | (
            hi.to(tl.uint16, bitcast=True).to(tl.uint32) << 16
        )
        y = (
            Out.to(tl.pointer_type(tl.uint32))
            + dst[:, None] * 1024
            + (n // 2 + tl.arange(0, N // 2))[None, :]
        )
        tl.store(y, bits, active[:, None], cache_modifier=STREAM)
    else:
        y = Out + dst[:, None] * 2048 + (n + tl.arange(0, N))[None, :]
        tl.store(y, out, active[:, None], cache_modifier=STREAM)


@triton.jit
def _down_store(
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
    EARLY: tl.constexpr,
    PACK: tl.constexpr,
    STREAM: tl.constexpr,
    UNROLL: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // (2048 // N)
    n = (pid % (2048 // N)) * N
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
                EARLY,
                PACK,
                STREAM,
                UNROLL,
                WEIGHT_FIRST,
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
                EARLY,
                PACK,
                STREAM,
                UNROLL,
                WEIGHT_FIRST,
            )


def apply(
    c,
    m=128,
    n=256,
    k=64,
    warps=8,
    stages=1,
    early=True,
    pack=False,
    stream="",
    unroll=1,
    weight_first=False,
    res=None,
):
    return launch(
        c,
        c.q,
        c.s,
        c.routes,
        c.counts,
        m,
        n,
        k,
        warps,
        stages,
        early,
        pack,
        stream,
        unroll,
        weight_first,
        res,
    )


def launch(
    c,
    q,
    s,
    routes,
    counts,
    m=128,
    n=512,
    k=64,
    warps=16,
    stages=1,
    early=True,
    pack=False,
    stream="",
    unroll=1,
    weight_first=False,
    res=None,
    plan=None,
):
    md = split(counts, m) if plan is None else plan
    assert md[-1].numel() == 65536 // m + 127
    y = torch.empty((65536, 2048), device=q.device, dtype=torch.bfloat16)
    op = _down_store[(md[-1].numel() * (2048 // n),)](
        q,
        c.w2_weight,
        s,
        c.w2_weight_scale,
        routes,
        y,
        *md,
        m,
        n,
        k,
        early,
        pack,
        stream,
        unroll,
        weight_first,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    if res is not None:
        res.update(regs=op.n_regs, spills=op.n_spills, shared=op.metadata.shared)
    return y
