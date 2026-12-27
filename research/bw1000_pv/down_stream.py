"""Short-K expert projection; retain sorted BF16 rows and the existing weighted reduction."""

import torch
import triton
import triton.language as tl

from backends.hygon_bw1000.prefill_moe import _tile_experts, expert_row_tiles


@triton.jit
def _ordered_down(X, W, XS, WS, Ends, TileEnds, Owner, Y,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  PN: tl.constexpr = 1):
    pid = tl.program_id(0)
    tile = pid // (2048 // BN)
    expert = tl.load(Owner + tile)
    if expert < 128:
        start = tl.load(Ends + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert)
        first = tl.load(TileEnds + expert - 1, expert > 0, 0)
        row = start + (tile - first) * BM + tl.arange(0, BM)
        col = (pid % (2048 // BN)) * BN + tl.arange(0, BN)
        # Only valid experts can own a tile. Reuse the first row on masked
        # outputs to avoid row masks at each global load or any invalid read.
        safe = tl.where(row < stop, row, start)
        k = tl.arange(0, BK)
        xptr = X + safe[:, None] * 768 + k[None, :]
        pos = expert * (2048 * 768) + (col // PN) * (PN * 768) + col % PN * BK
        wptr = W + pos[:, None] + k[None, :]
        acc = tl.zeros((BM, BN), tl.int32)
        for k0 in range(0, 768, BK):
            x = tl.load(xptr + k0)
            w = tl.load(wptr + k0 * PN)
            acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
        row_scale = tl.load(XS + safe)
        col_scale = tl.load(WS + expert * 2048 + col)
        v = acc.to(tl.float32) * row_scale[:, None] * col_scale[None, :]
        tl.store(Y + row[:, None] * 2048 + col[None, :], v, row[:, None] < stop)


# Compare the existing 8-wave short loop with a 4-wave square (as in the
# preceding Gate/Up), then reduce padding or change inner step independently.
DOWN = {
    "d_hoist": (128, 128, 128, 8, 2),
    "d_shallow": (128, 128, 64, 8, 2),
    "d_square": (128, 128, 64, 4, 1),
    "d_narrow": (64, 128, 64, 4, 1),
    "d_wide": (64, 256, 64, 4, 1),
}


# The K slice equals the original dot-product tile. PN=1 retains
# conventional row-major weights with identical indexing and dispatch.
DOWN_PANELS = {
    "dn_row": ("d_hoist",1),
    "dn_16": ("d_hoist",16),
    "dn_128": ("d_hoist",128),
    "dn_sqrow": ("d_square",1),
    "dn_sq16": ("d_square",16),
    "dn_sq128": ("d_square",128),
}


def spec(name):
    config,pn = DOWN_PANELS[name]
    return pn,DOWN[config][2]


def weight(w, layout, reverse=False):
    assert tuple(w.shape)==(128,2048,768) and w.dtype==torch.int8 and w.is_contiguous()
    n,k=layout
    assert n in (1,16,128) and k in (64,128)
    if n==1:
        return w
    axes=(768//k,n) if reverse else (n,768//k)
    return w.view(128,2048//n,*axes,k).transpose(2,3).contiguous().view_as(w)


def direct(x, w, xs, ws, counts, name):
    config,pn = DOWN_PANELS.get(name,(name,1))
    bm, bn, bk, warps, stages = DOWN[config]
    tiles = 65536 // bm + 127
    ends, tile_ends = expert_row_tiles(counts, block_m=bm)
    owner = torch.empty(tiles, device=x.device, dtype=torch.int32)
    _tile_experts[(triton.cdiv(tiles, 16),)](tile_ends, owner, tiles, 128, num_warps=4)
    out = torch.empty((65536, 2048), device=x.device, dtype=torch.bfloat16)
    k = _ordered_down[(tiles * (2048 // bn),)](
        x, w, xs, ws, ends, tile_ends, owner, out, bm, bn, bk, pn,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False,
    )
    return out, k
