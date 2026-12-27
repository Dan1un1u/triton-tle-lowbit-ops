"""Alternative contracts: group scale produced by the twin epilogue and consumed by Down."""

import torch
import triton
import triton.language as tl
from qwen3_int8.int8_gemm import expert_row_tiles
from qwen3_int8 import t150_moe as tm
from portable.swiglu import _swiglu_codes
from mlp_kernels import _dot_twins


@triton.jit
def _quant_tile(
    X, W, S, SW, Q, QS, expert, left, high, column, BM: tl.constexpr, GS: tl.constexpr
):
    start = tl.minimum(left, 65536 - BM)
    r = start + tl.arange(0, BM)
    valid = (r >= left) & (r < high)
    act = _dot_twins(X, W, S, SW, expert, start, column, BM, 64).to(tl.float32)
    if GS == 128:
        peak = tl.max(tl.abs(act), 1)
        scale = peak * (1.0 / 127.0)
        q = _swiglu_codes(act, scale[:, None])
        tl.store(QS + r * 3 + column, scale, valid)
    else:
        z = tl.reshape(act, (BM, 2, 64))
        scale = tl.max(tl.abs(z), 2) * (1.0 / 127.0)
        q = tl.reshape(_swiglu_codes(z, scale[:, :, None]), (BM, 128))
        tl.store(
            QS + r[:, None] * 6 + 2 * column + tl.arange(0, 2)[None, :],
            scale,
            valid[:, None],
        )
    tl.store(
        Q + r[:, None] * 384 + column * 128 + tl.arange(0, 128)[None, :],
        q,
        valid[:, None],
    )


@triton.jit
def _group_gate(X, W, S, SW, Ends, Tiles, Lookup, Q, QS, GS: tl.constexpr):
    p = tl.program_id(0)
    tile = p // 3
    column = p % 3
    expert = tl.load(Lookup + tile)
    if expert < 128:
        begin = tl.load(Ends + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert)
        first = tl.load(Tiles + expert - 1, expert > 0, 0)
        low = begin + (tile - first) * 256
        if stop - low <= 128:
            _quant_tile(X, W, S, SW, Q, QS, expert, low, stop, column, 128, GS)
        else:
            _quant_tile(X, W, S, SW, Q, QS, expert, low, stop, column, 256, GS)


@triton.jit
def _group_down_tile(
    X,
    W,
    S,
    SW,
    Routes,
    Z,
    expert,
    left,
    stop,
    n,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GS: tl.constexpr,
    BK: tl.constexpr,
    REPLICATE: tl.constexpr,
):
    first = tl.minimum(left, 65536 - BM)
    r = first + tl.arange(0, BM)
    col = n + tl.arange(0, BN)
    active = (r >= left) & (r < stop)
    a = tl.make_block_ptr(X, (65536, 384), (384, 1), (first, 0), (BM, BK), (1, 0))
    b = tl.make_block_ptr(
        W + expert.to(tl.int64) * 2048 * 384,
        (384, 2048),
        (1, 384),
        (0, n),
        (BK, BN),
        (0, 1),
    )
    ws = tl.load(SW + expert * 2048 + col).to(tl.float32)
    if REPLICATE:
        acci = tl.zeros((BM, BN), tl.int32)
        for _ in range(384 // BK):
            acci = tl.dot(tl.load(a), tl.load(b), acci, out_dtype=tl.int32)
            a = tl.advance(a, (0, BK))
            b = tl.advance(b, (BK, 0))
        total = acci.to(tl.float32) * tl.load(S + r)[:, None]
    else:
        total = tl.zeros((BM, BN), tl.float32)
        for i in range(384 // GS):
            acc = tl.zeros((BM, BN), tl.int32)
            rs = tl.load(S + r * (384 // GS) + i)
            for _ in tl.static_range(GS // BK):
                acc = tl.dot(tl.load(a), tl.load(b), acc, out_dtype=tl.int32)
                a = tl.advance(a, (0, BK))
                b = tl.advance(b, (BK, 0))
            total = total + acc.to(tl.float32) * rs[:, None]
    y = total * ws[None, :]
    route = tl.load(Routes + r, active, 0)
    tl.store(Z + route[:, None] * 2048 + col[None, :], y, active[:, None])


@triton.jit
def _group_down(
    X,
    W,
    S,
    SW,
    Routes,
    Ends,
    Tiles,
    Lookup,
    Z,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GS: tl.constexpr,
    BK: tl.constexpr,
    REPLICATE: tl.constexpr,
):
    p = tl.program_id(0)
    tile = p // (2048 // BN)
    col = p % (2048 // BN) * BN
    expert = tl.load(Lookup + tile)
    if expert < 128:
        begin = tl.load(Ends + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert)
        first = tl.load(Tiles + expert - 1, expert > 0, 0)
        low = begin + (tile - first) * BM
        if BM == 128 and stop - low <= 64:
            _group_down_tile(
                X,
                W,
                S,
                SW,
                Routes,
                Z,
                expert,
                low,
                stop,
                col,
                64,
                BN,
                GS,
                BK,
                REPLICATE,
            )
        else:
            _group_down_tile(
                X,
                W,
                S,
                SW,
                Routes,
                Z,
                expert,
                low,
                stop,
                col,
                BM,
                BN,
                GS,
                BK,
                REPLICATE,
            )


def split(counts, bm):
    ends, tiles = expert_row_tiles(counts, block_m=bm)
    cap = 65536 // bm + 127
    ids = torch.empty((cap,), device=counts.device, dtype=torch.int32)
    tm._fill_tile_experts[(129,)](tiles, ids, 128, cap, num_warps=2)
    return ends, tiles, ids


def resources(res, kernel):
    if res is not None:
        res.update(
            regs=kernel.n_regs,
            spills=kernel.n_spills,
            shared=kernel.metadata.shared,
            int8_mma="matrix.mad.i32" in kernel.asm.get("llir", ""),
        )


def gate(c, gs, res=None):
    assert gs in (64, 128)
    md = split(c.counts, 256)
    q = torch.empty((65536, 384), device=c.codes.device, dtype=torch.int8)
    scale = torch.empty((65536, 384 // gs), device=c.codes.device, dtype=torch.float32)
    k = _group_gate[(md[2].numel() * 3,)](
        c.ec,
        c.w13_weight,
        c.es,
        c.w13_weight_scale,
        *md,
        q,
        scale,
        gs,
        num_warps=8,
        num_stages=2,
        enable_fp_fusion=False,
    )
    resources(res, k)
    return q, scale


def down(c, q, s, gs, bm=128, bn=256, bk=64, w=8, res=None):
    md = split(c.counts, bm)
    out = torch.empty((65536, 2048), device=q.device, dtype=torch.bfloat16)
    k = _group_down[(md[2].numel() * (2048 // bn),)](
        q,
        c.w2_weight,
        s,
        c.w2_weight_scale,
        c.routes,
        *md,
        out,
        bm,
        bn,
        gs,
        bk,
        s.ndim == 1,
        num_stages=1,
        num_warps=w,
        enable_fp_fusion=False,
    )
    resources(res, k)
    return out
