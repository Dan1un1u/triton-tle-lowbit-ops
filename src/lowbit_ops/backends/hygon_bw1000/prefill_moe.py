"""Use the HCU projection registers for the Gate/Up product before row quantization."""

import torch
import triton
import triton.language as tl

from lowbit_ops.ops.swiglu.kernels import _swiglu_round_codes
from lowbit_ops.ops.gemm.kernels import expert_row_tiles
from lowbit_ops.ops.gemm.gpu import _scaled_gemm_tile


def gate_weight_column_order(tensor, *, packed):
    """Convert aligned Gate/Up columns and their per-channel scales."""
    if tensor.ndim not in (2, 3) or tensor.shape[1] != 1536 or not tensor.is_contiguous():
        raise ValueError("BW1000 Gate/Up expects 1536 contiguous columns")
    tiles = (2, 6) if packed else (6, 2)
    view = tensor.view(tensor.size(0), *tiles, 128, *tensor.shape[2:])
    return view.transpose(1, 2).contiguous().view_as(tensor)


@triton.jit
def _tile_experts(Ends, Owner, TILES: tl.constexpr, EXPERTS: tl.constexpr):
    tile = tl.program_id(0) * 16 + tl.arange(0, 16)
    end = tl.load(Ends + tl.arange(0, EXPERTS))
    expert = tl.sum((tile[:, None] >= end[None, :]).to(tl.int32), axis=1)
    tl.store(Owner + tile, expert, tile < TILES)


@triton.jit
def _expert_tile_coordinates(TILES: tl.constexpr, NCOLS: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    if GROUP_M == 1:
        return pid // NCOLS, pid % NCOLS
    group = pid // (GROUP_M * NCOLS)
    first = group * GROUP_M
    available = tl.minimum(TILES - first, GROUP_M)
    offset = pid % (GROUP_M * NCOLS)
    return first + offset % available, offset // available


@triton.jit
def _gate_product(
    X, W, XS, WS, Ends, TileEnds, Owner, Out, ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    Order=None, TILES: tl.constexpr = 0, GROUP_M: tl.constexpr = 1,
    PAIRED_WEIGHT: tl.constexpr = False, PAIRED_DOT: tl.constexpr = False,
):
    NCOLS: tl.constexpr = 768 // BLOCK_N
    tile, column = _expert_tile_coordinates(TILES, NCOLS, GROUP_M)
    expert = tl.load(Owner + tile)
    if expert < 128:
        start = tl.load(Ends + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert)
        tile0 = tl.load(TileEnds + expert - 1, expert > 0, 0)
        row0 = start + (tile - tile0) * BLOCK_M
        row = row0 + tl.arange(0, BLOCK_M)
        col = column * BLOCK_N + tl.arange(0, BLOCK_N)
        lane = tl.arange(0, BLOCK_K)
        if Order is not None:
            source = tl.load(Order + row, row < ROWS, other=0).to(tl.int32) // 8
        else:
            source = row
        xptr = X + source[:, None] * 2048 + lane[None, :]
        if PAIRED_DOT:
            cols = column * (2 * BLOCK_N) + tl.arange(0, 2 * BLOCK_N)
            wptr = W + (expert * 1536 + cols[:, None]) * 2048 + lane[None, :]
            acc = tl.zeros((BLOCK_M, 2 * BLOCK_N), tl.int32)
            for k in range(0, 2048, BLOCK_K):
                x = tl.load(xptr + k, row[:, None] < ROWS, 0)
                w = tl.load(wptr + k)
                acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
            sx = tl.load(XS + source, row < stop, 0)
            sw = tl.load(WS + expert * 1536 + cols)
            rounded = (acc.to(tl.float32) * sx[:, None] * sw[None, :]).to(tl.bfloat16).to(tl.float32)
            gate, up = tl.split(tl.trans(tl.reshape(rounded, (BLOCK_M, 2, BLOCK_N)), (0, 2, 1)))
        else:
            if PAIRED_WEIGHT:
                gate_col = column * (2 * BLOCK_N) + tl.arange(0, BLOCK_N)
                gap: tl.constexpr = BLOCK_N
            else:
                gate_col = col
                gap: tl.constexpr = 768
            gateptr = W + (expert * 1536 + gate_col[:, None]) * 2048 + lane[None, :]
            gacc = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
            uacc = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
            for k in range(0, 2048, BLOCK_K):
                x = tl.load(xptr + k, row[:, None] < ROWS, 0)
                wg = tl.load(gateptr + k)
                wu = tl.load(gateptr + gap * 2048 + k)
                gacc = tl.dot(x, tl.trans(wg), gacc, out_dtype=tl.int32)
                uacc = tl.dot(x, tl.trans(wu), uacc, out_dtype=tl.int32)
            sx = tl.load(XS + source, row < stop, 0)
            sg = tl.load(WS + expert * 1536 + gate_col)
            su = tl.load(WS + expert * 1536 + gap + gate_col)
            gate = (gacc.to(tl.float32) * sx[:, None] * sg[None, :]).to(tl.bfloat16).to(tl.float32)
            up = (uacc.to(tl.float32) * sx[:, None] * su[None, :]).to(tl.bfloat16).to(tl.float32)
        y = gate * up * (1.0 / (1.0 + tl.exp(-gate)))
        tl.store(Out + row[:, None] * 768 + col[None, :], y, row[:, None] < stop)


@triton.jit
def _encode_product(Y, Codes, Scale, ROWS: tl.constexpr, TILE_R: tl.constexpr):
    row = tl.program_id(0) * TILE_R + tl.arange(0, TILE_R)
    col = tl.arange(0, 1024)
    valid = (row[:, None] < ROWS) & (col[None, :] < 768)
    offset = row[:, None] * 768 + col[None, :]
    y = tl.load(Y + offset, valid, 0).to(tl.float32)
    scale = tl.max(tl.abs(y), axis=1) * (1.0 / 127.0)
    safe = tl.where(scale > 0.0, scale, 1.0)
    inv = 1.0 / safe
    estimate = y * inv[:, None]
    quotient = tl.fma(tl.fma(-estimate, safe[:, None], y), inv[:, None], estimate)
    tl.store(Codes + offset, _swiglu_round_codes(quotient), valid)
    tl.store(Scale + row, scale, row < ROWS)


@triton.jit
def _down_projection(
    X, W, XS, WS, Ends, TileEnds, Owner, Out,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    Order=None, TILES: tl.constexpr = 0, GROUP_M: tl.constexpr = 1,
):
    COLUMNS: tl.constexpr = 2048 // BLOCK_N
    tile, column = _expert_tile_coordinates(TILES, COLUMNS, GROUP_M)
    expert = tl.load(Owner + tile)
    if expert < 128:
        from0 = tl.load(Ends + expert - 1, expert > 0, 0)
        limit = tl.load(Ends + expert)
        first = tl.load(TileEnds + expert - 1, expert > 0, 0)
        subprogram = (tile - first) * COLUMNS + column
        if Order is not None:
            local_row = (tile - first) * BLOCK_M + tl.arange(0, BLOCK_M)
            global_row = from0 + local_row
            route = tl.load(Order + global_row, global_row < limit, other=0).to(tl.int32)
            target = Out + (route - local_row)[:, None] * 2048
        else:
            target = Out + from0 * 2048
        _scaled_gemm_tile(
            X + from0 * 768,W + expert * (2048 * 768),XS + from0,WS + expert * 2048,
            target,subprogram,limit-from0,2048,768,768,1,768,1,2048,1,
            BLOCK_M,BLOCK_N,BLOCK_K,
        )


def fused_gate_swiglu(x,w,xs,ws,counts,*,tile_m=64,tile_n=64,tile_k=64,warps=4,stages=1,
                       route_order=None, group_m=1, paired_weight=False, paired_dot=False):
    """Round through BF16 SwiGLU and scale each expert row to INT8.

    With route_order, read original token rows using the expert-sorted indices.
    """
    rows = route_order.numel() if route_order is not None else x.size(0)
    source_rows = rows // 8 if route_order is not None else rows
    if x.shape != (source_rows,2048) or w.shape != (128,1536,2048):
        raise ValueError("BW1000 MoE uses 128 experts with TP=1 Qwen3 Gate/Up weights")
    if route_order is not None and (rows % 8 or route_order.shape != (rows,)):
        raise ValueError("Expected eight ordered routes per original token")
    if (paired_weight and tile_n != 128) or (paired_dot and not paired_weight):
        raise ValueError("Paired Gate/Up uses contiguous 128-column tiles")
    ends,tile_ends=expert_row_tiles(counts,block_m=tile_m)
    tiles=min(rows,triton.cdiv(rows,tile_m)+127)
    owner=torch.empty(tiles,device=x.device,dtype=torch.int32)
    _tile_experts[(triton.cdiv(tiles,16),)](tile_ends,owner,tiles,128,num_warps=4)
    hidden=torch.empty((rows,768),device=x.device,dtype=torch.bfloat16)
    codes=torch.empty((rows,768),device=x.device,dtype=torch.int8)
    scale=torch.empty(rows,device=x.device,dtype=torch.float32)
    _gate_product[(tiles*(768//tile_n),)](
        x,w,xs,ws,ends,tile_ends,owner,hidden,rows,tile_m,tile_n,tile_k,route_order,tiles,group_m,
        paired_weight,paired_dot,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False,
    )
    _encode_product[(triton.cdiv(rows,16),)](
        hidden,codes,scale,rows,16,num_warps=4,num_stages=1,enable_fp_fusion=False,
    )
    return codes,scale


def indexed_down(x,w,xs,ws,counts,*,tile_m=64,tile_n=128,tile_k=128,warps=4,stages=1,
                 route_order=None, group_m=1):
    rows=x.size(0)
    if x.shape != (rows,768) or w.shape != (128,2048,768):
        raise ValueError("BW1000 MoE uses 128 experts with TP=1 Qwen3 Down weights")
    if route_order is not None and route_order.shape != (rows,):
        raise ValueError("Expected one destination route for each expert row")
    ends,tile_ends=expert_row_tiles(counts,block_m=tile_m)
    tiles=min(rows,triton.cdiv(rows,tile_m)+127)
    owner=torch.empty(tiles,device=x.device,dtype=torch.int32)
    _tile_experts[(triton.cdiv(tiles,16),)](tile_ends,owner,tiles,128,num_warps=4)
    out=torch.empty((rows,2048),device=x.device,dtype=torch.bfloat16)
    _down_projection[(tiles*(2048//tile_n),)](
        x,w,xs,ws,ends,tile_ends,owner,out,tile_m,tile_n,tile_k,route_order,tiles,group_m,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False,
    )
    return out
