"""Experimental whole-row quantization in the expert Gate/Up CTA."""

import torch
import triton
import triton.language as tl

from backends.hygon_bw1000.prefill_moe import _tile_experts, expert_row_tiles
from portable.swiglu import _swiglu_round_codes


@triton.jit
def _column(X, W, sx, WS, source, e, BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    # The frozen weights are already arranged in [6, Gate/Up, 128, K] pairs.
    lane = tl.arange(0, BK)
    c = BN * 256 + tl.arange(0, 256)
    x_base = X + source[:, None] * 2048 + lane[None, :]
    w_base = W + (e * 1536 + c[:, None]) * 2048 + lane[None, :]
    acc = tl.zeros((BM, 256), tl.int32)
    for k in range(0, 2048, BK):
        x = tl.load(x_base + k)
        w = tl.load(w_base + k)
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
    sw = tl.load(WS + e * 1536 + c)
    p = (acc.to(tl.float32) * sx[:, None] * sw[None, :]).to(tl.bfloat16).to(tl.float32)
    gate, up = tl.split(tl.trans(tl.reshape(p, (BM, 2, 128)), (0, 2, 1)))
    return (gate * up * (1.0 / (1.0 + tl.exp(-gate)))).to(tl.bfloat16)


@triton.jit
def _commit(C, y, row, stop, safe, inv, j: tl.constexpr):
    v = y.to(tl.float32)
    estimate = v * inv[:, None]
    quotient = tl.fma(tl.fma(-estimate, safe[:, None], v), inv[:, None], estimate)
    offsets = row[:, None] * 768 + j * 128 + tl.arange(0, 128)[None, :]
    tl.store(C + offsets, _swiglu_round_codes(quotient), row[:, None] < stop)


@triton.jit
def _gate_and_encode(X, W, XS, WS, Ends, TileEnds, Owner, Order, C, S,
                     BM: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    e = tl.load(Owner + tile)
    if e < 128:
        start = tl.load(Ends + e - 1, e > 0, 0)
        stop = tl.load(Ends + e)
        first = tl.load(TileEnds + e - 1, e > 0, 0)
        row = start + (tile - first) * BM + tl.arange(0, BM)
        source = tl.load(Order + row, row < stop, 0).to(tl.int32) // 8
        sx = tl.load(XS + source)
        # Keep all six pieces in registers through the whole-row reduction.
        v0 = _column(X, W, sx, WS, source, e, 0, BM, BK)
        v1 = _column(X, W, sx, WS, source, e, 1, BM, BK)
        v2 = _column(X, W, sx, WS, source, e, 2, BM, BK)
        v3 = _column(X, W, sx, WS, source, e, 3, BM, BK)
        v4 = _column(X, W, sx, WS, source, e, 4, BM, BK)
        v5 = _column(X, W, sx, WS, source, e, 5, BM, BK)
        p0 = tl.maximum(tl.abs(v0), tl.abs(v1))
        p1 = tl.maximum(tl.abs(v2), tl.abs(v3))
        p2 = tl.maximum(tl.abs(v4), tl.abs(v5))
        peak = tl.maximum(tl.maximum(p0, p1), p2).to(tl.float32)
        scale = tl.max(peak, axis=1) * (1.0 / 127.0)
        safe = tl.where(scale > 0, scale, 1.0)
        inv = 1.0 / safe
        _commit(C, v0, row, stop, safe, inv, 0)
        _commit(C, v1, row, stop, safe, inv, 1)
        _commit(C, v2, row, stop, safe, inv, 2)
        _commit(C, v3, row, stop, safe, inv, 3)
        _commit(C, v4, row, stop, safe, inv, 4)
        _commit(C, v5, row, stop, safe, inv, 5)
        tl.store(S + row, scale, row < stop)


def whole_row(x, w, xs, ws, counts, order, bm):
    tiles = 65536 // bm + 127
    ends, tile_ends = expert_row_tiles(counts, block_m=bm)
    owner = torch.empty(tiles, device=x.device, dtype=torch.int32)
    _tile_experts[(triton.cdiv(tiles, 16),)](tile_ends, owner, tiles, 128, num_warps=4)
    codes = torch.empty((65536, 768), device=x.device, dtype=torch.int8)
    scales = torch.empty(65536, device=x.device, dtype=torch.float32)
    _gate_and_encode[(tiles,)](
        x, w, xs, ws, ends, tile_ends, owner, order, codes, scales, bm, 64,
        num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    return codes, scales
