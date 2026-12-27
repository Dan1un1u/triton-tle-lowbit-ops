"""Paired Gate/Up and row-scale experiments for the 384-wide TP shard."""

import torch
import triton
import triton.language as tl
from portable.swiglu import _swiglu_store_pair
from portable.swiglu import _swiglu_codes
from triton.language.extra.corex import libdevice
from qwen3_int8 import t150_moe as tm
from qwen3_int8.int8_gemm import expert_row_tiles


def pair_weights(layer):
    def transform(x):
        shape = x.shape
        return x.view(128, 2, 384, -1).transpose(1, 2).contiguous().view(shape)

    return transform(layer.w13_weight), transform(layer.w13_weight_scale)


@triton.jit
def _dot_pair(
    X,
    W,
    XS,
    WS,
    index,
    first,
    low,
    high,
    BM: tl.constexpr,
    BK: tl.constexpr,
    RAW: tl.constexpr,
):
    a = tl.make_block_ptr(X, (65536, 2048), (2048, 1), (first, 0), (BM, BK), (1, 0))
    b = tl.make_block_ptr(
        W + index.to(tl.int64) * 256 * 2048,
        (2048, 256),
        (1, 2048),
        (0, 0),
        (BK, 256),
        (0, 1),
    )
    cols = tl.arange(0, 256)
    s = tl.load(WS + index * 256 + cols).to(tl.float32)
    acc = tl.zeros((BM, 256), tl.int32)
    for _ in range(2048 // BK):
        acc = tl.dot(tl.load(a), tl.load(b), acc, out_dtype=tl.int32)
        a = tl.advance(a, (0, BK))
        b = tl.advance(b, (BK, 0))
    r = first + tl.arange(0, BM)
    rs = tl.load(XS + r).to(tl.float32)
    rounded = (acc.to(tl.float32) * rs[:, None] * s[None, :]).to(tl.bfloat16)
    if RAW:
        return rounded
    else:
        gate, up = tl.split(tl.reshape(rounded.to(tl.float32), (BM, 128, 2)))
        return (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)


@triton.jit
def _pair_tile(
    X,
    W,
    XS,
    WS,
    Y,
    YS,
    expert,
    low,
    high,
    column,
    BM: tl.constexpr,
    BK: tl.constexpr,
    MODE: tl.constexpr,
):
    first = tl.minimum(low, 65536 - BM)
    row = first + tl.arange(0, BM)
    mask = (row >= low) & (row < high)
    if MODE == 0:
        z = _dot_pair(X, W, XS, WS, expert * 3 + column, first, low, high, BM, BK, True)
        tl.store(
            Y + row[:, None] * 768 + column * 256 + tl.arange(0, 256)[None, :],
            z,
            mask[:, None],
        )
    elif MODE == 1:
        z = _dot_pair(
            X, W, XS, WS, expert * 3 + column, first, low, high, BM, BK, False
        )
        tl.store(
            Y + row[:, None] * 384 + column * 128 + tl.arange(0, 128)[None, :],
            z,
            mask[:, None],
        )
    else:
        a = _dot_pair(X, W, XS, WS, expert * 3, first, low, high, BM, BK, False)
        b = _dot_pair(X, W, XS, WS, expert * 3 + 1, first, low, high, BM, BK, False)
        c = _dot_pair(X, W, XS, WS, expert * 3 + 2, first, low, high, BM, BK, False)
        f = tl.maximum(
            tl.abs(a.to(tl.float32)),
            tl.maximum(tl.abs(b.to(tl.float32)), tl.abs(c.to(tl.float32))),
        )
        s = tl.max(f, 1) * (1.0 / 127.0)
        dest = Y + row[:, None] * 384 + tl.arange(0, 128)[None, :]
        tl.store(dest, _swiglu_codes(a.to(tl.float32), s[:, None]), mask[:, None])
        tl.store(dest + 128, _swiglu_codes(b.to(tl.float32), s[:, None]), mask[:, None])
        tl.store(dest + 256, _swiglu_codes(c.to(tl.float32), s[:, None]), mask[:, None])
        tl.store(YS + row, s, mask)


@triton.jit
def _paired_gate(
    X,
    W,
    XS,
    WS,
    Ends,
    Tiles,
    Lookup,
    Y,
    YS,
    BM: tl.constexpr,
    SHORT: tl.constexpr,
    BK: tl.constexpr,
    MODE: tl.constexpr,
):
    pid = tl.program_id(0)
    if MODE == 2:
        tile = pid
        column = 0
    else:
        tile = pid // 3
        column = pid % 3
    expert = tl.load(Lookup + tile)
    if expert < 128:
        left = tl.load(Ends + expert - 1, expert > 0, 0)
        high = tl.load(Ends + expert)
        start = tl.load(Tiles + expert - 1, expert > 0, 0)
        low = left + (tile - start) * BM
        if SHORT and high - low <= SHORT:
            _pair_tile(X, W, XS, WS, Y, YS, expert, low, high, column, SHORT, BK, MODE)
        else:
            _pair_tile(X, W, XS, WS, Y, YS, expert, low, high, column, BM, BK, MODE)


@triton.jit
def _row_value(G, offset, RAW: tl.constexpr):
    if RAW:
        v = tl.load(G.to(tl.pointer_type(tl.uint32)) + offset)
        g = v.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        u = (v >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        return (g * tl.sigmoid(g) * u).to(tl.bfloat16).to(tl.float32)
    else:
        return tl.load(G + offset).to(tl.float32)


@triton.jit
def _finish_rows(G, Y, YS, RAW: tl.constexpr, BM: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.arange(0, 128)
    i = r[:, None] * 384 + n[None, :]
    a = _row_value(G, i, RAW)
    b = _row_value(G, i + 128, RAW)
    c = _row_value(G, i + 256, RAW)
    s = tl.max(tl.maximum(tl.abs(a), tl.maximum(tl.abs(b), tl.abs(c))), 1) * (
        1.0 / 127.0
    )
    tl.store(Y + i, _swiglu_codes(a, s[:, None]))
    tl.store(Y + i + 128, _swiglu_codes(b, s[:, None]))
    tl.store(Y + i + 256, _swiglu_codes(c, s[:, None]))
    tl.store(YS + r, s)


def pair_launch(x, scale, counts, weights, mode, bm, short, warps, stages, res=None):
    ends, tiles = expert_row_tiles(counts, block_m=bm)
    cap = triton.cdiv(65536, bm) + 127
    lut = torch.empty((cap,), device=x.device, dtype=torch.int32)
    tm._fill_tile_experts[(129,)](tiles, lut, 128, cap, num_warps=2)
    q = torch.empty((65536, 384), device=x.device, dtype=torch.int8)
    s = torch.empty((65536,), device=x.device, dtype=torch.float32)
    partial = (
        q
        if mode == 2
        else torch.empty(
            (65536, 768 if not mode else 384), device=x.device, dtype=torch.bfloat16
        )
    )
    g = _paired_gate[(cap * (1 if mode == 2 else 3),)](
        x,
        weights[0],
        scale,
        weights[1],
        ends,
        tiles,
        lut,
        partial,
        s,
        bm,
        short,
        64,
        mode,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    if mode != 2:
        _finish_rows[(65536 // 4,)](
            partial, q, s, mode == 0, 4, num_warps=4, enable_fp_fusion=False
        )
    if res is not None:
        res.update(
            registers=g.n_regs,
            spills=g.n_spills,
            shared_bytes=g.metadata.shared,
            int8_mma="matrix.mad.i32" in g.asm.get("llir", ""),
        )
    return q, s


@triton.jit
def _dot_twins(
    X,
    W,
    XS,
    WS,
    expert,
    first,
    group,
    BM: tl.constexpr,
    BK: tl.constexpr,
    PRECISE: tl.constexpr = False,
    ROWS: tl.constexpr = 65536,
):
    base = W + expert.to(tl.int64) * (768 * 2048)
    a = tl.make_block_ptr(X, (ROWS, 2048), (2048, 1), (first, 0), (BM, BK), (1, 0))
    g = tl.make_block_ptr(
        base, (2048, 768), (1, 2048), (0, group * 128), (BK, 128), (0, 1)
    )
    u = tl.make_block_ptr(
        base, (2048, 768), (1, 2048), (0, group * 128 + 384), (BK, 128), (0, 1)
    )
    col = expert * 768 + group * 128 + tl.arange(0, 128)
    sg = tl.load(WS + col).to(tl.float32)
    su = tl.load(WS + col + 384).to(tl.float32)
    ag = tl.zeros((BM, 128), tl.int32)
    au = tl.zeros((BM, 128), tl.int32)
    for _ in range(2048 // BK):
        tile = tl.load(a)
        wg = tl.load(g)
        wu = tl.load(u)
        ag = tl.dot(tile, wg, ag, out_dtype=tl.int32)
        au = tl.dot(tile, wu, au, out_dtype=tl.int32)
        a = tl.advance(a, (0, BK))
        g = tl.advance(g, (BK, 0))
        u = tl.advance(u, (BK, 0))
    scale = tl.load(XS + first + tl.arange(0, BM)).to(tl.float32)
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
    if PRECISE == 1:
        return (gate * (1.0 / (1.0 + libdevice.exp(-gate))) * up).to(tl.bfloat16)
    elif PRECISE == 2:
        # Generated from BF16 operand enumeration in boundary_test.py on
        # this backend. Only the normal-product interval [-13, 1e6] is
        # covered. This is an arithmetic boundary, not a model threshold.
        z = gate * tl.sigmoid(gate)
        z = tl.where(gate == 0.78515625, 0.5392377376556396, z)
        return (z * up).to(tl.bfloat16)
    elif PRECISE == 3:
        z = gate * tl.sigmoid(gate)
        adjust = (gate == 0.78515625).to(tl.int32)
        y = (z.to(tl.int32, bitcast=True) + adjust).to(tl.float32, bitcast=True)
        return (y * up).to(tl.bfloat16)
    else:
        return (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)


@triton.jit
def _twins_tile(
    X,
    W,
    XS,
    WS,
    Y,
    YS,
    expert,
    low,
    high,
    column,
    BM: tl.constexpr,
    BK: tl.constexpr,
    JOINT: tl.constexpr,
    PRECISE: tl.constexpr = False,
):
    first = tl.minimum(low, 65536 - BM)
    row = first + tl.arange(0, BM)
    mask = (row >= low) & (row < high)
    dest = Y + row[:, None] * 384 + tl.arange(0, 128)[None, :]
    if not JOINT:
        z = _dot_twins(X, W, XS, WS, expert, first, column, BM, BK, PRECISE)
        tl.store(dest + column * 128, z, mask[:, None])
    else:
        a = _dot_twins(X, W, XS, WS, expert, first, 0, BM, BK)
        b = _dot_twins(X, W, XS, WS, expert, first, 1, BM, BK)
        c = _dot_twins(X, W, XS, WS, expert, first, 2, BM, BK)
        f = tl.maximum(
            tl.abs(a.to(tl.float32)),
            tl.maximum(tl.abs(b.to(tl.float32)), tl.abs(c.to(tl.float32))),
        )
        s = tl.max(f, 1) * (1.0 / 127.0)
        tl.store(dest, _swiglu_codes(a.to(tl.float32), s[:, None]), mask[:, None])
        tl.store(dest + 128, _swiglu_codes(b.to(tl.float32), s[:, None]), mask[:, None])
        tl.store(dest + 256, _swiglu_codes(c.to(tl.float32), s[:, None]), mask[:, None])
        tl.store(YS + row, s, mask)


@triton.jit
def _twin_gate(
    X,
    W,
    XS,
    WS,
    Ends,
    Tiles,
    Lookup,
    Y,
    YS,
    BM: tl.constexpr,
    SHORT: tl.constexpr,
    BK: tl.constexpr,
    JOINT: tl.constexpr,
    PRECISE: tl.constexpr = False,
):
    pid = tl.program_id(0)
    if JOINT:
        tile = pid
        column = 0
    else:
        tile = pid // 3
        column = pid % 3
    expert = tl.load(Lookup + tile)
    if expert < 128:
        left = tl.load(Ends + expert - 1, expert > 0, 0)
        high = tl.load(Ends + expert)
        start = tl.load(Tiles + expert - 1, expert > 0, 0)
        low = left + (tile - start) * BM
        if SHORT and high - low <= SHORT:
            _twins_tile(
                X,
                W,
                XS,
                WS,
                Y,
                YS,
                expert,
                low,
                high,
                column,
                SHORT,
                BK,
                JOINT,
                PRECISE,
            )
        else:
            _twins_tile(
                X, W, XS, WS, Y, YS, expert, low, high, column, BM, BK, JOINT, PRECISE
            )


@triton.jit
def _two_bf16(p):
    x = tl.load(p)
    lo = x.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    hi = (x >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    return lo, hi


@triton.jit
def _finish_packed(G, Y, YS, BM: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.arange(0, 64)
    i = r[:, None] * 192 + n[None, :]
    p = G.to(tl.pointer_type(tl.uint32)) + i
    a, b = _two_bf16(p)
    c, d = _two_bf16(p + 64)
    e, f = _two_bf16(p + 128)
    v0 = tl.maximum(tl.abs(a), tl.abs(b))
    v1 = tl.maximum(tl.abs(c), tl.abs(d))
    v2 = tl.maximum(tl.abs(e), tl.abs(f))
    s = tl.max(tl.maximum(v0, tl.maximum(v1, v2)), 1) * (1.0 / 127.0)
    dest = Y.to(tl.pointer_type(tl.uint16)) + i
    _swiglu_store_pair(dest, a, b, s[:, None])
    _swiglu_store_pair(dest + 64, c, d, s[:, None])
    _swiglu_store_pair(dest + 128, e, f, s[:, None])
    tl.store(YS + r[:, None] + n[None, :], s[:, None], n[None, :] == 0)


def twin_launch(
    x,
    scale,
    counts,
    weights,
    mode,
    bm,
    short,
    warps,
    stages,
    res=None,
    plan=None,
    precise=False,
):
    assert not precise or mode == 3
    cap = triton.cdiv(65536, bm) + 127
    if plan is None:
        ends, tiles = expert_row_tiles(counts, block_m=bm)
        lut = torch.empty((cap,), device=x.device, dtype=torch.int32)
        tm._fill_tile_experts[(129,)](tiles, lut, 128, cap, num_warps=2)
    else:
        ends, tiles, lut = plan
        assert lut.numel() == cap and bm == 256
    q = torch.empty((65536, 384), device=x.device, dtype=torch.int8)
    s = torch.empty((65536,), device=x.device, dtype=torch.float32)
    partial = (
        q
        if mode == 4
        else torch.empty((65536, 384), device=x.device, dtype=torch.bfloat16)
    )
    if mode == 5:
        g = _paired_gate[(cap * 3,)](
            x,
            weights[0],
            scale,
            weights[1],
            ends,
            tiles,
            lut,
            partial,
            s,
            bm,
            short,
            64,
            1,
            num_warps=warps,
            num_stages=stages,
            enable_fp_fusion=False,
        )
    else:
        g = _twin_gate[(cap * (1 if mode == 4 else 3),)](
            x,
            weights[0],
            scale,
            weights[1],
            ends,
            tiles,
            lut,
            partial,
            s,
            bm,
            short,
            64,
            mode == 4,
            precise,
            num_warps=warps,
            num_stages=stages,
            enable_fp_fusion=False,
        )
    if mode != 4:
        _finish_packed[(65536 // 2,)](
            partial, q, s, 2, num_warps=2, enable_fp_fusion=False
        )
    if res is not None:
        res.update(
            registers=g.n_regs,
            spills=g.n_spills,
            shared_bytes=g.metadata.shared,
            int8_mma="matrix.mad.i32" in g.asm.get("llir", ""),
        )
    return q, s


@triton.jit
def _down_columns(
    X, W, S, SW, Routes, Ends, Tiles, Lookup, Output, offset, WIDTH: tl.constexpr
):
    # Use the original full-stride expert allocation. No sliced weight repacking.
    pid = tl.program_id(0)
    tile = pid // (WIDTH // 256)
    expert = tl.load(Lookup + tile)
    if expert < 128:
        start = tl.load(Ends + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert)
        first = tl.load(Tiles + expert - 1, expert > 0, 0)
        m = (tile - first) * 128
        n = pid % (WIDTH // 256) * 256
        # _compute_expert_tile will add expert*WIDTH internally.
        adjust = expert * (2048 - WIDTH) + offset
        begin = start + m
        if stop - begin <= 64:
            tm._compute_expert_tile(
                X,
                W + adjust * 384,
                S,
                SW + adjust,
                Routes,
                Output,
                pid,
                expert,
                start,
                stop,
                begin,
                m,
                n,
                WIDTH,
                384,
                True,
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
                Routes,
                Output,
                pid,
                expert,
                start,
                stop,
                begin,
                m,
                n,
                WIDTH,
                384,
                True,
                128,
                256,
                64,
                False,
                False,
                True,
                65536,
                True,
            )


def metadata(counts):
    ends, tiles = expert_row_tiles(counts, block_m=128)
    cap = 65536 // 128 + 127
    lut = torch.empty((cap,), device=counts.device, dtype=torch.int32)
    tm._fill_tile_experts[(129,)](tiles, lut, 128, cap, num_warps=2)
    return ends, tiles, lut


def columns(layer, x, s, routes, meta, offset, width):
    if (
        width not in (256, 512, 1024, 2048)
        or offset % width
        or not 0 <= offset <= 2048 - width
    ):
        raise ValueError((offset, width))
    out = torch.empty((65536, width), device=x.device, dtype=torch.bfloat16)
    _down_columns[(meta[2].numel() * (width // 256),)](
        x,
        layer.w2_weight,
        s,
        layer.w2_weight_scale,
        routes,
        *meta,
        out,
        offset,
        width,
        num_warps=8,
        num_stages=1,
    )
    return out
