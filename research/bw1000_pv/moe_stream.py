"""Use route validity once per row. Padded expert tails always point to token zero."""

import torch
import triton
import triton.language as tl

from backends.hygon_bw1000.prefill_moe import (
    _tile_experts, expert_row_tiles, _expert_tile_coordinates, _encode_product,
)


@triton.jit
def _stream_rows(X,W,XS,WS,Order,Y,e,origin,stop,column,
                 BM: tl.constexpr, BK: tl.constexpr, PART: tl.constexpr, PREFETCH: tl.constexpr):
    # Keep each 128-column Gate stripe adjacent to its corresponding Up stripe.
    N: tl.constexpr = 128 // PART
    row = origin + tl.arange(0, BM)
    source = tl.load(Order + row, row < stop, 0).to(tl.int32) // 8
    j = tl.arange(0, 2 * N)
    c = (column // PART) * 256 + (column % PART) * N + (j // N) * 128 + j % N
    lane = tl.arange(0, BK)
    px = X + source[:, None] * 2048 + lane[None, :]
    pw = W + (e * 1536 + c[:, None]) * 2048 + lane[None, :]
    acc = tl.zeros((BM, 2 * N), tl.int32)
    if PREFETCH:
        x = tl.load(px)
        w = tl.load(pw)
        for k in range(BK, 2048, BK):
            xn = tl.load(px + k)
            wn = tl.load(pw + k)
            acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
            x, w = xn, wn
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
    else:
        for k in range(0, 2048, BK):
            x = tl.load(px + k)
            w = tl.load(pw + k)
            acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
    sx = tl.load(XS + source)
    sw = tl.load(WS + e * 1536 + c)
    projected = (acc.to(tl.float32) * sx[:, None] * sw[None, :]).to(tl.bfloat16).to(tl.float32)
    gate, up = tl.split(tl.trans(tl.reshape(projected, (BM, 2, N)), (0, 2, 1)))
    out = gate * up * (1.0 / (1.0 + tl.exp(-gate)))
    offset = row[:, None] * 768 + column * N + tl.arange(0, N)[None, :]
    tl.store(Y + offset, out, row[:, None] < stop)


@triton.jit
def _paired_stream(X, W, XS, WS, Ends, TileEnds, Owner, Order, Y,
                   TILES: tl.constexpr, GROUP: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                   PART: tl.constexpr, PREFETCH: tl.constexpr, TAIL: tl.constexpr):
    tile, column = _expert_tile_coordinates(TILES, 6 * PART, GROUP)
    e = tl.load(Owner + tile)
    if e < 128:
        start = tl.load(Ends + e - 1, e > 0, 0)
        stop = tl.load(Ends + e)
        first = tl.load(TileEnds + e - 1, e > 0, 0)
        origin = start + (tile - first) * BM
        if TAIL > 0:
            # One uniform branch per workgroup. Reuse the 128-row tile map.
            # Only a short final tile can lower its row count. The wide
            # branch makes two neighbouring half-panels one physical panel.
            if stop - origin <= 64:
                if TAIL == 1:
                    if column % 2 == 0:
                        _stream_rows(X,W,XS,WS,Order,Y,e,origin,stop,column//2,64,BK,1,PREFETCH)
                else:
                    _stream_rows(X,W,XS,WS,Order,Y,e,origin,stop,column,64,BK,PART,PREFETCH)
            else:
                _stream_rows(X,W,XS,WS,Order,Y,e,origin,stop,column,BM,BK,PART,PREFETCH)
        else:
            _stream_rows(X,W,XS,WS,Order,Y,e,origin,stop,column,BM,BK,PART,PREFETCH)



# Change one mechanism at a time: hoist validity, reuse expert weights,
# overlap the next K slice, trade weight traffic for one more activation load.
STREAMS = {
    "hoist": (64, 1, 1, False),
    "reuse": (64, 1, 8, False),
    "overlap": (64, 1, 1, True),
    "square": (128, 2, 1, False),
    "short_wide": (128, 2, 1, False),
    "short_keep": (128, 2, 1, False),
    "square_overlap": (128, 2, 1, True),
    # C151. The same 128x128 tile on eight waves controls for CTA size.
    # Wide consumes both strips sharing the same activation, tall consumes
    # two adjacent sets of rows sharing weight bytes. The latter pads more.
    "octet": (128, 2, 1, False),
    "wide8": (128, 1, 1, False),
    "tall8": (256, 2, 1, False),
    "square4_rows": (128, 2, 4, False),
}


def gate(x, w, xs, ws, counts, order, name):
    bm, part, group, prefetch = STREAMS[name]
    tiles = 65536 // bm + 127
    ends, tile_ends = expert_row_tiles(counts, block_m=bm)
    owner = torch.empty(tiles, device=x.device, dtype=torch.int32)
    _tile_experts[(triton.cdiv(tiles, 16),)](tile_ends, owner, tiles, 128, num_warps=4)
    hidden = torch.empty((65536, 768), device=x.device, dtype=torch.bfloat16)
    codes = torch.empty_like(hidden, dtype=torch.int8)
    scale = torch.empty(65536, device=x.device, dtype=torch.float32)
    kernel = _paired_stream[(tiles * 6 * part,)](
        x, w, xs, ws, ends, tile_ends, owner, order, hidden,
        tiles, group, bm, 64, part, prefetch, {"short_wide": 1, "short_keep": 2}.get(name, 0),
        num_warps=8 if name in ("octet","wide8","tall8") else 4,
        num_stages=1, enable_fp_fusion=False,
    )
    _encode_product[(4096,)](
        hidden, codes, scale, 65536, 16, num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    return codes, scale, kernel
