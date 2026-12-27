"""Integer activation expansion and exact eight-way reduction microdiagnostics."""

import torch
import triton
import triton.language as tl
from qwen3_int8 import t150_moe as tm
from mlp_kernels import metadata


@triton.jit
def _expand_rows(
    X,
    S,
    Idx,
    A,
    AS,
    BM: tl.constexpr,
    W: tl.constexpr,
    READ: tl.constexpr,
    WRITE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BM + tl.arange(0, BM)
    r = tl.load(Idx + row).to(tl.int32) >> 3
    col = tl.arange(0, W)
    val = tl.load(X + r[:, None] * W + col[None, :], cache_modifier=READ)
    tl.store(A + row[:, None] * W + col[None, :], val, cache_modifier=WRITE)
    s = tl.load(S + r)
    tl.store(AS + row, s)


def expand(codes, s, routes, bm, warps, word, read="", write=""):
    y = torch.empty((65536, 2048), dtype=torch.int8, device=codes.device)
    scale = torch.empty((65536, *s.shape[1:]), dtype=torch.float32, device=s.device)
    dtype = {1: torch.int8, 2: torch.int16, 4: torch.int32}[word]
    _expand_rows[(65536 // bm,)](
        codes.view(dtype),
        s,
        routes,
        y.view(dtype),
        scale,
        bm,
        2048 // word,
        read,
        write,
        num_warps=warps,
    )
    return y, scale


@triton.jit
def _merge8(
    X,
    W,
    Y,
    INV,
    STRIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PERMUTE: tl.constexpr,
    PAIR: tl.constexpr,
    READ: tl.constexpr,
):
    p = tl.program_id(0)
    r = p // (2048 // BN) * BM + tl.arange(0, BM)
    c = (p % (2048 // BN)) * BN + tl.arange(0, BN)
    load_col = (c // STRIDE) * 65536 * STRIDE + (c % STRIDE)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    alt = tl.full((BM, BN), 0.0, tl.float32)
    for k in tl.static_range(8):
        dst = r * 8 + k
        if PERMUTE:
            src = tl.load(INV + dst).to(tl.int32)
        else:
            src = dst
        w = tl.load(W + dst).to(tl.float32)
        x = tl.load(
            X + src[:, None] * STRIDE + load_col[None, :], cache_modifier=READ
        ).to(tl.float32)
        if PAIR and k % 2 == 1:
            alt = alt + x * w[:, None]
        else:
            acc = acc + x * w[:, None]
    if PAIR:
        acc = acc + alt
    tl.store(Y + r[:, None] * 2048 + c[None, :], acc)


def merge(x, w, bm, bn, warps, fused=True, pair=False, read="", stride=2048, inv=None):
    y = torch.empty((8192, 2048), device=x.device, dtype=torch.bfloat16)
    _merge8[(8192 // bm * (2048 // bn),)](
        x,
        w,
        y,
        inv if inv is not None else w,
        stride,
        bm,
        bn,
        inv is not None,
        pair,
        read,
        num_warps=warps,
        enable_fp_fusion=fused,
    )
    return y


@triton.jit
def _down_band(
    X,
    W,
    S,
    SW,
    R,
    Ends,
    Tiles,
    Lut,
    Out,
    BAND: tl.constexpr,
    SCATTER: tl.constexpr,
    SWIZZLE: tl.constexpr,
):
    pid = tl.program_id(0)
    if SWIZZLE:
        tile = pid % 639
        col = pid // 639 * 256
    else:
        tile = pid // 8
        col = pid % 8 * 256
    expert = tl.load(Lut + tile)
    if expert < 128:
        start = tl.load(Ends + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert)
        first = tl.load(Tiles + expert - 1, expert > 0, 0)
        m = (tile - first) * 128
        n = col % BAND
        adjust = expert * (2048 - BAND) + col - n
        begin = start + m
        output = Out + (col // BAND) * 65536 * BAND
        if stop - begin <= 64:
            tm._compute_expert_tile(
                X,
                W + adjust * 384,
                S,
                SW + adjust,
                R,
                output,
                pid,
                expert,
                start,
                stop,
                begin,
                m,
                n,
                BAND,
                384,
                SCATTER,
                64,
                256,
                64,
                False,
                False,
                True,
                65536,
                True,
            )
        else:
            tm._compute_expert_tile(
                X,
                W + adjust * 384,
                S,
                SW + adjust,
                R,
                output,
                pid,
                expert,
                start,
                stop,
                begin,
                m,
                n,
                BAND,
                384,
                SCATTER,
                128,
                256,
                64,
                False,
                False,
                True,
                65536,
                True,
            )


def down_band(layer, x, s, routes, counts, band, scatter=True, swizzle=False):
    md = metadata(counts)
    out = torch.empty(
        (2048 // band, 65536, band), device=x.device, dtype=torch.bfloat16
    )
    _down_band[(md[2].numel() * 8,)](
        x,
        layer.w2_weight,
        s,
        layer.w2_weight_scale,
        routes,
        *md,
        out,
        band,
        scatter,
        swizzle,
        num_warps=8,
        num_stages=1,
    )
    return out
