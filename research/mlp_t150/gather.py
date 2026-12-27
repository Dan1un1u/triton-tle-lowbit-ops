"""Eliminate the 128 MiB input expansion under identical twin Gate/Up epilogue."""

import torch
import triton
import triton.language as tl

from grouped import split
from mlp_kernels import _finish_packed


@triton.jit
def _address_tile(
    X,
    W,
    S,
    SW,
    R,
    Z,
    expert,
    low,
    stop,
    group,
    BM: tl.constexpr,
    BK: tl.constexpr,
    READ: tl.constexpr,
    SPLIT: tl.constexpr,
    ORDER: tl.constexpr,
):
    first = tl.minimum(low, 65536 - BM)
    outrow = first + tl.arange(0, BM)
    src = tl.load(R + outrow).to(tl.int32) // 8
    n = group * 128 + tl.arange(0, 128)
    k = tl.arange(0, BK)
    a = X + src[:, None] * 2048 + k[None, :]
    a = tl.max_contiguous(tl.multiple_of(a, (1, 16)), (1, 16))
    base = W + expert * (768 * 2048)
    g = tl.make_block_ptr(
        base, (2048, 768), (1, 2048), (0, group * 128), (BK, 128), (0, 1)
    )
    u = tl.make_block_ptr(
        base, (2048, 768), (1, 2048), (0, group * 128 + 384), (BK, 128), (0, 1)
    )
    sg = tl.load(SW + expert * 768 + n).to(tl.float32)
    su = tl.load(SW + expert * 768 + n + 384).to(tl.float32)
    ag = tl.zeros((BM, 128), tl.int32)
    au = tl.zeros((BM, 128), tl.int32)
    for i in range(2048 // BK):
        if ORDER:
            wg = tl.load(g)
            wu = tl.load(u)
        v = tl.load(a + i * BK, cache_modifier=READ)
        if not ORDER:
            wg = tl.load(g)
            wu = tl.load(u)
        ag = tl.dot(v, wg, ag, out_dtype=tl.int32)
        au = tl.dot(v, wu, au, out_dtype=tl.int32)
        g = tl.advance(g, (BK, 0))
        u = tl.advance(u, (BK, 0))
    scale = tl.load(S + src).to(tl.float32)
    gate = (
        (ag.to(tl.float32) * scale[:, None] * sg[None, :])
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    up = (
        (au.to(tl.float32) * scale[:, None] * su[None, :])
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    z = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)
    tl.store(
        Z + outrow[:, None] * 384 + n[None, :],
        z,
        ((outrow >= low) & (outrow < stop))[:, None],
    )


@triton.jit
def _address_gate(
    X,
    W,
    S,
    SW,
    R,
    Z,
    Ends,
    Tiles,
    Owners,
    BM: tl.constexpr,
    BK: tl.constexpr,
    READ: tl.constexpr,
    SPLIT: tl.constexpr,
    ORDER: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // 3
    group = pid % 3
    expert = tl.load(Owners + tile)
    if expert < 128:
        lo = tl.load(Ends + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert)
        first = tl.load(Tiles + expert - 1, expert > 0, 0)
        low = lo + (tile - first) * BM
        if SPLIT and stop - low <= BM // 2:
            _address_tile(
                X,
                W,
                S,
                SW,
                R,
                Z,
                expert,
                low,
                stop,
                group,
                BM // 2,
                BK,
                READ,
                SPLIT,
                ORDER,
            )
        else:
            _address_tile(
                X, W, S, SW, R, Z, expert, low, stop, group, BM, BK, READ, SPLIT, ORDER
            )


def gathered(
    c, bm=256, bk=64, warps=8, stages=2, read="", tail=True, order=False, res=None
):
    meta = split(c.counts, bm)
    partial = torch.empty((65536, 384), device=c.codes.device, dtype=torch.bfloat16)
    k = _address_gate[(meta[2].numel() * 3,)](
        c.codes,
        c.w13_weight,
        c.scales,
        c.w13_weight_scale,
        c.routes,
        partial,
        *meta,
        bm,
        bk,
        read,
        tail,
        order,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    q = torch.empty_like(partial, dtype=torch.int8)
    scale = torch.empty((65536,), device=c.codes.device, dtype=torch.float32)
    _finish_packed[(65536 // 2,)](
        partial, q, scale, 2, num_warps=2, enable_fp_fusion=False
    )
    if res is not None:
        res.update(
            regs=k.n_regs,
            spills=k.n_spills,
            smem=k.metadata.shared,
            tcu="matrix.mad.i32" in k.asm.get("llir", ""),
        )
    return q, scale
