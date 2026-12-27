"""C161. Separate static INT8 weight layout from live activation reordering.

A panel contains exactly the 64 K values consumed in one 128 x 128
Gate/Up iteration. Preserve the physical Gate/Up ordering and the entire
numerical epilogue. The optional 8x activation expansion is paid on every
graph replay. No activation is cached across invocations.
"""
import torch
import triton
import triton.language as tl

from backends.hygon_bw1000.prefill_moe import (
    _tile_experts, expert_row_tiles, _expert_tile_coordinates, _encode_product,
)

# Unique-token X, routed X and W test separate causes of locality loss.
PANELS = {
    "pweight": (0, True),
    "pinput": (1, False),
    "pgather": (2, False),
    "pdual": (1, True),
    "pplaced": (2, True),
}


# Keep the 128x128 product constant. Change how much of N one 64-byte
# stripe spans before advancing K, then allow a full 128-byte sector.
from panel_contract import LAYOUTS, MV_MODE
PANELS.update(dict.fromkeys(LAYOUTS,(0,True)))

# C184. Compare two views of the same right input. Only pack_kn and
# pack4_kn extend the p16n resident contract. Other names are replay-only.
GATE_FORM = {
    #              packed,  N, K, direct, waves, stages
    "flat_nk":    (False,1536,64,False,4,1),
    "flat_kn":    (False,1536,64,True, 4,1),
    "pack_kn":    (True,   16,64,True, 4,1),
    "pack128_kn": (True,  128,64,True, 4,1),
    "flat8_nk":   (False,1536,64,False,8,2),
    "flat8_kn":   (False,1536,64,True, 8,2),
    "pack8_nk":   (True,   16,64,False,8,2),
    "pack8_kn":   (True,   16,64,True, 8,2),
    "pack4_nk":   (True,   16,64,False,4,2),
    "pack4_kn":   (True,   16,64,True, 4,2),
    # C188. Complete the 2 x 2 x 2 design (storage x view x stages).
    # Also cost one extra stage and a 128B physical K panel separately.
    "flat4_nk":   (False,1536,64,False,4,2),
    "flat4_kn":   (False,1536,64,True, 4,2),
    "pack3_kn":   (True,   16,64,True, 4,3),
    "p128s2_kn":  (True,  128,64,True, 4,2),
    "p16k128_kn": (True,   16,128,True,4,2),
}
# C247 changes only the workgroup order. A typical expert has four
# full 128-row tiles. The guard in the common mapper handles the last group.
GATE_FORM["pack4_group"] = GATE_FORM["pack4_kn"]
LAYOUTS={**LAYOUTS,**{k:t[1:3] for k,t in GATE_FORM.items()}}
PANELS.update({k:(0,t[0]) for k,t in GATE_FORM.items()})


def weight(w, spec=(1536,64)):
    assert w.shape == (128, 1536, 2048) and w.dtype == torch.int8 and w.is_contiguous()
    n,k = spec
    # Pairing of Gate and Up columns is preserved. Outputs and all
    # per-channel scales still use their original channel numbers.
    return w.view(128,1536//n,n,2048//k,k).transpose(2,3).contiguous().view_as(w)


def original(w, spec):
    n,k = spec
    return w.view(128,1536//n,2048//k,n,k).transpose(2,3).contiguous().view_as(w)


@triton.jit
def _activation_panel(X, Order, Z, EXPAND: tl.constexpr):
    M: tl.constexpr = 65536 if EXPAND else 8192
    rows = tl.program_id(0) * 128 + tl.arange(0, 128)
    j = tl.program_id(1)
    cols = tl.arange(0, 64)
    src = tl.load(Order + rows).to(tl.int32) // 8 if EXPAND else rows
    block = tl.load(X + src[:,None] * 2048 + j * 64 + cols[None,:])
    tl.store(Z + (j * M + rows[:,None]) * 64 + cols[None,:], block)


@triton.jit
def _square_panels(X, W, XS, WS, Ends, TileEnds, Owner, Order, Y,
                   TILES: tl.constexpr, LAYOUT: tl.constexpr, PACK: tl.constexpr,
                   PN: tl.constexpr, PK: tl.constexpr, STYLE: tl.constexpr,
                   DIRECT: tl.constexpr = False, GROUP_M: tl.constexpr = 1):
    tile, column = _expert_tile_coordinates(TILES, 12, GROUP_M)
    e = tl.load(Owner + tile)
    if e < 128:
        start = tl.load(Ends + e - 1, e > 0, 0)
        stop = tl.load(Ends + e)
        first = tl.load(TileEnds + e - 1, e > 0, 0)
        row = start + (tile-first)*128 + tl.arange(0,128)
        source = tl.load(Order + row, row<stop, 0).to(tl.int32)//8
        j = tl.arange(0,128)
        c = column//2*256 + column%2*64 + j//64*128 + j%64
        lane = tl.arange(0,64)
        if LAYOUT == 2:
            base = tl.where(row < stop, row, 0)
            px = X + base[:,None]*64 + lane[None,:]
        elif LAYOUT == 1:
            px = X + source[:,None]*64 + lane[None,:]
        else:
            px = X + source[:,None]*2048 + lane[None,:]
        sxk: tl.constexpr = 65536 if LAYOUT == 2 else (8192 if LAYOUT == 1 else 1)
        if PACK and PN == 1536:
            pos = c*PK
        elif PACK:
            pos = (c//PN)*(PN*2048) + (c%PN)*PK
        else:
            pos = c*2048
        if DIRECT:
            pw = W + e * (1536*2048) + pos[None,:] + lane[:,None]
        else:
            pw = W + e * (1536*2048) + pos[:,None] + lane[None,:]
        acc = tl.zeros((128,128), tl.int32)
        for k in range(0,2048,64):
            x = tl.load(px + k * sxk)
            if not PACK:
                at = k
            elif STYLE == 1:
                at = k*PN
            else:
                at = (k//PK)*(PN*PK)+k%PK
                # Every induction step is 64, PK is a multiple of 64.
                # Some compilers lose the low zero bits after the remainder.
                if STYLE == 2:
                    at = tl.multiple_of(at,64)
            w = tl.load(pw + at)
            if DIRECT:
                acc = tl.dot(x, w, acc, out_dtype=tl.int32)
            else:
                acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
        sx = tl.load(XS + source)
        sw = tl.load(WS + e*1536 + c)
        pair = (acc.to(tl.float32) * sx[:,None] * sw[None,:]).to(tl.bfloat16).to(tl.float32)
        gate, up = tl.split(tl.trans(tl.reshape(pair,(128,2,64)),(0,2,1)))
        out = gate * up * (1.0 / (1.0 + tl.exp(-gate)))
        dest = row[:,None]*768 + column*64 + tl.arange(0,64)[None,:]
        tl.store(Y + dest, out, row[:,None] < stop)


def apply(x,w,xs,ws,counts,order,name,*,style=None):
    layout, packed = PANELS[name]
    assert w.shape == (128,1536,2048)
    pn, pk = LAYOUTS.get(name,(1536,64))
    if style is None:
        style = 1 if pk==64 and name!="palign" else 2
    assert style in (0,1,2) and (style!=1 or pk==64)
    assert w.is_contiguous() and x.shape == (8192,2048) and x.is_contiguous()
    tiles = 65536//128+127
    ends,tile_ends = expert_row_tiles(counts, block_m=128)
    owner = torch.empty(tiles, device=x.device, dtype=torch.int32)
    _tile_experts[(triton.cdiv(tiles,16),)](tile_ends, owner, tiles, 128, num_warps=4)
    transform = None
    if layout:
        rows = 65536 if layout == 2 else 8192
        panel = x.new_empty((32, rows, 64))
        transform = _activation_panel[(rows//128,32)](x,order,panel,layout==2,num_warps=4)
        x = panel
    hidden=torch.empty((65536,768), device=x.device, dtype=torch.bfloat16)
    codes=torch.empty_like(hidden, dtype=torch.int8)
    scales=torch.empty(65536,device=x.device,dtype=torch.float32)
    direct, waves, stages = GATE_FORM[name][3:] if name in GATE_FORM else (False,4,1)
    kernel = _square_panels[(tiles*12,)](
        x,w,xs,ws,ends,tile_ends,owner,order,hidden,tiles,layout,packed,pn,pk,style,direct,
        4 if name=="pack4_group" else 1,
        num_warps=waves,num_stages=stages,enable_fp_fusion=False,
    )
    _encode_product[(4096,)](
        hidden,codes,scales,65536,16,num_warps=4,num_stages=1,enable_fp_fusion=False,
    )
    return codes,scales,kernel,transform
