"""Short-K expert projection; retain sorted BF16 rows and the existing weighted reduction."""

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from backends.hygon_bw1000.prefill_moe import _tile_experts, expert_row_tiles, _expert_tile_coordinates


@triton.jit
def _ordered_down(X, W, XS, WS, Ends, TileEnds, Owner, Y,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  PN: tl.constexpr = 1, DIRECT: tl.constexpr = False,
                  LOCAL: tl.constexpr = False, UNIT: tl.constexpr = False,
                  GROUP_M: tl.constexpr = 1):
    tile, column = _expert_tile_coordinates(65536 // BM + 127, 2048 // BN, GROUP_M)
    expert = tl.load(Owner + tile)
    if expert < 128:
        start = tl.load(Ends + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert)
        first = tl.load(TileEnds + expert - 1, expert > 0, 0)
        row = start + (tile - first) * BM + tl.arange(0, BM)
        col = column * BN + tl.arange(0, BN)
        # Only valid experts can own a tile. Reuse the first row on masked
        # outputs to avoid row masks at each global load or any invalid read.
        safe = tl.where(row < stop, row, start)
        k = tl.arange(0, BK)
        if LOCAL:
            off = (tile - first) * BM + tl.arange(0, BM)
            local = tl.where(off < stop-start, off, 0)
            xptr = X + start*768 + local[:, None]*768 + k[None, :]
        else:
            xptr = X + safe[:, None] * 768 + k[None, :]
        pos = expert * (2048 * 768) + (col // PN) * (PN * 768) + col % PN * BK
        if DIRECT:
            wptr = W + pos[None, :] + k[:, None]
        else:
            wptr = W + pos[:, None] + k[None, :]
        acc = tl.zeros((BM, BN), tl.int32)
        STRIDE: tl.constexpr = 1 if UNIT else BK
        END: tl.constexpr = 768 // BK if UNIT else 768
        for step in range(0, END, STRIDE):
            k0 = step * BK if UNIT else step
            x = tl.load(xptr + k0)
            w = tl.load(wptr + k0 * PN)
            if DIRECT:
                acc = tl.dot(x, w, acc, out_dtype=tl.int32)
            else:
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
    "d_overlap": (128, 128, 64, 4, 2),
    "d_narrow": (64, 128, 64, 4, 1),
    "d_wide": (64, 256, 64, 4, 1),
}


@triton.jit
def _linear_down(X,W,XS,WS,Ends,TileEnds,Owner,Y,
                 PN:tl.constexpr,STYLE:tl.constexpr):
    # Fixed geometry of the official project implementation. Keep
    # (expert-local) m masks instead of aliasing a partial tile to row 0.
    pid = tl.program_id(0)
    tile = pid//16
    e = tl.load(Owner+tile)
    if e<128:
        base=tl.load(Ends+e-1,e>0,0)
        stop=tl.load(Ends+e)
        first=tl.load(TileEnds+e-1,e>0,0)
        r=(tile-first)*128 + tl.arange(0,128)
        c=pid%16*128 + tl.arange(0,128)
        a0=X+base*768
        w0=W+e*(2048*768)
        sa=XS+base
        sw=WS+e*2048
        y0=Y+base*2048
        n=stop-base
        acc=tl.zeros((128,128),tl.int32)
        for step in range(6):
            d=step*128+tl.arange(0,128)
            # The alias diagnostic alone redirects padded X loads.
            if STYLE==2:
                rr=tl.where(r<n,r,0)
            else:
                rr=r
            ax=a0+rr[:,None]*768+d[None,:]
            if PN==1:
                wc=c*768
            else:
                wc=(c//PN)*PN*768+(c%PN)*128
            if PN==1:
                wt=w0+d[:,None]+wc[None,:]
            else:
                wt=w0+step*(PN*128)+tl.arange(0,128)[:,None]+wc[None,:]
            if STYLE==0:
                x=tle.load(ax,mask=(r[:,None]<n)&(d[None,:]<768),other=0,is_async=True)
                w=tle.load(wt,mask=(d[:,None]<768)&(c[None,:]<2048),other=0,is_async=True)
            elif STYLE==1:
                x=tl.load(ax,(r[:,None]<n)&(d[None,:]<768),0)
                w=tl.load(wt,(d[:,None]<768)&(c[None,:]<2048),0)
            elif STYLE==2:
                x=tl.load(ax)
                w=tl.load(wt)
            else:
                x=tl.load(ax,r[:,None]<n,0)
                w=tl.load(wt)
            acc=tl.dot(x,w,acc,out_dtype=tl.int32)
        sx=tl.load(sa+r,r<n,0).to(tl.float32)
        sc=tl.load(sw+c,c<2048,0).to(tl.float32)
        val=acc.to(tl.float32)*sx[:,None]*sc[None,:]
        tl.store(y0+r[:,None]*2048+c[None,:],val,mask=(r[:,None]<n)&(c[None,:]<2048))


LINEAR = {"dt_async":(1,0),"dt_sync":(1,1),"dt_alias":(1,2),"dt_slim":(1,3),
          "dt_16":(16,0),"dt_128":(128,0),"dt_sync16":(16,1)}

# C182. Same six integer dots and addresses, three source-level switches.
# Bit 0 directs the right input into [K,N], bit 1 changes only the
# origin of X indices, bit 2 expresses K iteration in tile units.
SPELLINGS = {f"form{i}": (bool(i&1),bool(i&2),bool(i&4)) for i in range(8)}

# C245. Transfer Gate's right-hand load pattern to the short-K projection.
# All use the same pack4_kn Gate and mix. PN=1 leaves Decode weights intact.
# A larger PN changes only the resident Down weight layout. It is replay-only
# unless the corresponding single-row Decode layout is measured as well.
DIRECT_DOWN = {
    "cd_block4": ("d_hoist", 1),     # order four consecutive rows before moving to the next N tile
    "cd_base":   ("d_hoist", 1),     # 8 waves, K128, 2 stages
    "cd_slice":  ("d_shallow", 1),   # 8 waves, K64, 2 stages
    "cd_four":   ("d_overlap", 1),   # 4 waves, K64, 2 stages
    "cd_single": ("d_square", 1),    # 4 waves, K64, 1 stage
    "cd_panel":  ("d_overlap", 16),  # 4 waves, K64, 2 stages, aligned panel
    "cd_panel8": ("d_shallow", 16),  # 8 waves, K64, 2 stages, aligned panel
}


# The K slice equals the original dot-product tile. PN=1 retains
# conventional row-major weights with identical indexing and dispatch.
DOWN_PANELS = {
    **DIRECT_DOWN,
    **{k:("d_hoist",v[0]) for k,v in LINEAR.items()},
    **dict.fromkeys(SPELLINGS,("d_hoist",1)),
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
    if name in LINEAR:
        k=_linear_down[(tiles*16,)](x,w,xs,ws,ends,tile_ends,owner,out,*LINEAR[name],
            num_warps=warps,num_stages=stages,enable_fp_fusion=False)
        return out,k
    k = _ordered_down[(tiles * (2048 // bn),)](
        x, w, xs, ws, ends, tile_ends, owner, out, bm, bn, bk, pn,
        *SPELLINGS.get(name, (name in DIRECT_DOWN, False, False)),
        4 if name == "cd_block4" else 1,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False,
    )
    return out, k
