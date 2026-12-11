from functools import lru_cache

import torch
import triton
import triton.language as tl

@triton.jit
def resident_selected(q, k, v, qs, ks, head_ids, q_tiles, mask_bank, numer, peak, mass,
                   TOTAL_Q: tl.constexpr, TOTAL_K: tl.constexpr, W: tl.constexpr,
                   Q_HEAD_STRIDE: tl.constexpr, Q_TOKEN_STRIDE: tl.constexpr,
                   FIRST, SPLITS: tl.constexpr, SPLIT_START, LOCAL_K: tl.constexpr,
                   BQ: tl.constexpr, BK: tl.constexpr, TAIL: tl.constexpr,
                   PV_TRANSPOSED: tl.constexpr, PACKED: tl.constexpr, SELECTED_TILES: tl.constexpr):
    lane = tl.program_id(1)
    h = tl.load(head_ids + lane).to(tl.int32)
    kv = h // 8
    local_qb = tl.program_id(0)
    qb = tl.load(q_tiles+lane).to(tl.int32) if SELECTED_TILES else local_qb
    seg = tl.program_id(2) + SPLIT_START
    row = qb * BQ
    col = seg * BK
    a = tl.load(tl.make_block_ptr(q + h * Q_HEAD_STRIDE, (TOTAL_Q, 128), (Q_TOKEN_STRIDE, 1),
                                   (FIRST + row, 0), (BQ, 128), (1, 0)))
    b = tl.load(tl.make_block_ptr(k + kv * TOTAL_K * 128, (TOTAL_K, 128), (128, 1),
                                   (col, 0), (BK, 128), (1, 0)))
    qr = tl.arange(0, BQ)
    kr = tl.arange(0, BK)
    q_scale = tl.load(qs + h * TOTAL_Q + FIRST + row + qr)
    k_scale = tl.load(ks + kv * TOTAL_K + col + kr)
    raw = tl.dot(b, tl.trans(a), out_dtype=tl.int32)
    score = (raw.to(tl.float32) * q_scale[None, :]) * k_scale[:, None]
    if TAIL:
        address = mask_bank + (qb * LOCAL_K + tl.program_id(2) + 1) * BK * BQ
    else:
        address = mask_bank
    mask = tl.load(tl.make_block_ptr(address, (BK, BQ), (BQ, 1), (0, 0), (BK, BQ), (1, 0)))
    masked = score + (mask - 1.0) * 10000.0
    anchor = tl.max(masked, axis=0)
    p = tl.exp(masked - anchor[None, :]) * mask
    row_in_output = local_qb * BQ
    stat_off = (lane * SPLITS + seg) * W + row_in_output
    tl.store(peak + stat_off + qr, anchor)
    tl.store(mass + stat_off + qr, tl.sum(p, axis=0))
    value_tile = tl.load(tl.make_block_ptr(v + kv * TOTAL_K * 128, (TOTAL_K, 128), (128, 1),
                                            (col, 0), (BK, 128), (1, 0)))
    if PV_TRANSPOSED:
        y = tl.trans(tl.dot(tl.trans(p.to(tl.bfloat16)), value_tile, out_dtype=tl.float32))
    else:
        y = tl.dot(tl.trans(value_tile), p.to(tl.bfloat16), out_dtype=tl.float32)
    if PACKED:
        ob = tl.make_block_ptr(numer + (lane * SPLITS + seg) * W * 128, (W, 128),
                              (128, 1), (row_in_output, 0), (BQ, 128), (1, 0))
        tl.store(ob, tl.trans(y))
    else:
        ob = tl.make_block_ptr(numer + (lane * SPLITS + seg) * 128 * W, (128, W),
                               (W, 1), (0, row_in_output), (128, BQ), (1, 0))
        tl.store(ob, y)


@triton.jit
def copy_repaired(numer,head_ids,q_tiles,out,W:tl.constexpr,FIRST,CHUNK:tl.constexpr,SELECTED_TILES:tl.constexpr):
    lane=tl.program_id(1)
    head=tl.load(head_ids+lane).to(tl.int32)
    indices=tl.program_id(0)*CHUNK+tl.arange(0,CHUNK)
    row=indices//128
    channel=indices%128
    value=tl.load(numer+lane*W*128+indices)
    tile_offset = tl.load(q_tiles+lane).to(tl.int32)*W if SELECTED_TILES else 0
    tl.store(out+((FIRST+tile_offset+row)*32+head)*128+channel,value)


def _mask_bank(device, bq, bk, win):
    qpos = torch.arange(win, device=device).view(win // bq, 1, 1, bq)
    kpos = torch.arange(win, device=device).view(1, win // bk, bk, 1)
    mask = (kpos <= qpos).reshape(-1, bk, bq).float()
    return torch.cat((torch.ones_like(mask[:1]), mask), dim=0).contiguous()


@lru_cache(maxsize=8)
def _prefill_mask_bank(device, stream, bq, bk, win):
    # CUDA stream identity keeps first-use initialization ordered with its consumers.
    return _mask_bank(device, bq, bk, win)


def build(q,k,v,qs,ks,bq,bk,win,plan,output,*,selected_tiles=False, packed_metadata=False,
          copy_block=4096):
    heads,nq,width=q.shape
    nk=k.size(1)
    assert heads==32 and width==128 and nq%win==nk%bk==win%bq==win%bk==0
    q_head_stride,q_token_stride,q_dim_stride=q.stride()
    assert q_dim_stride==1 and (q_head_stride,q_token_stride) in ((nq*width,width),(width,heads*width))
    assert (nk-nq)%bk==0 and plan
    capacity=max(len(group) for _,group in plan)
    assert capacity
    if packed_metadata:
        assert selected_tiles
        for first,group in plan:
            assert first % win == 0 and 0 <= first < nq and len(group)==len(set(group))
            assert all(0<=head<heads and 0<=tile<win//bq for head,tile in group)
    work=[]
    if packed_metadata:
        host_heads,host_tiles=[],[]
        for first,group in plan:
            start=len(host_heads)
            for head,tile in group:
                host_heads.append(head)
                host_tiles.append(tile)
            work.append((first,start,len(group)))
        indices = torch.tensor((host_heads,host_tiles),device=q.device,dtype=torch.int32)
        work=[(first,count,indices[0,start:start+count],indices[1,start:start+count])
              for first,start,count in work]
    else:
        for start,group in plan:
            if selected_tiles:
                ids,tiles=zip(*group)
                assert all(0<=tile<win//bq for tile in tiles)
            else:
                ids=group
                tiles=None
            assert all(0<=h<heads for h in ids) and len(group)==len(set(group))
            ids=torch.tensor(ids,device=q.device,dtype=torch.int32)
            device_tiles=torch.tensor(tiles,device=q.device,dtype=torch.int32) if tiles is not None else ids
            work.append((start,len(group),ids,device_tiles))
    rows=bq if selected_tiles else win
    assert copy_block in (4096, 8192) and rows * 128 % copy_block == 0
    query_steps=(qs*160000.0).contiguous()
    assert v.is_contiguous()
    split_cap=nk//bk
    partial=torch.empty((capacity,rows,split_cap,128),device=q.device,dtype=torch.float32)
    peaks=torch.empty((capacity,split_cap,rows),device=q.device,dtype=torch.float32)
    masses=torch.empty_like(peaks)
    stream = torch.cuda.current_stream(q.device).cuda_stream if packed_metadata else None
    mask_bank = (_prefill_mask_bank(q.device,stream,bq,bk,win) if packed_metadata
                 else _mask_bank(q.device,bq,bk,win))
    opts=dict(exp_range="-72:48",isCloseMemoryAsync=True,num_stages=1,enable_fp_fusion=False)

    def repair():
        for first,count,ids,tiles in work:
            left=(nk-nq+first)//bk
            active=left+win//bk
            if left:
                resident_selected[(rows//bq,count,left)](
                    q,k,v,query_steps,ks,ids,tiles,mask_bank,partial,peaks,masses,
                    nq,nk,rows,q_head_stride,q_token_stride,first,active,0,win//bk,bq,bk,False,True,True,selected_tiles,**opts)
            resident_selected[(rows//bq,count,win//bk)](
                q,k,v,query_steps,ks,ids,tiles,mask_bank,partial,peaks,masses,
                nq,nk,rows,q_head_stride,q_token_stride,first,active,left,win//bk,bq,bk,True,True,True,selected_tiles,**opts)
            peak=peaks.reshape(-1)[:count*active*rows].view(count,active,rows)
            mass=masses.reshape(-1)[:count*active*rows].view_as(peak)
            factor=(peak-peak.amax(dim=1,keepdim=True)).exp()
            factor=factor/(factor*mass).sum(dim=1,keepdim=True).clamp_min(1.e-20)
            partial_view=partial.view(-1)[:count*active*rows*128].view(count,active,rows,128)
            weighted=partial_view*factor[...,None]
            combined=weighted.sum(dim=1)
            copy_repaired[(rows*128//copy_block,count)](
                combined,ids,tiles,output,rows,first,copy_block,selected_tiles,enable_fp_fusion=False)
    return repair
