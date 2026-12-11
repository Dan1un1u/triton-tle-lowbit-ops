import torch
import triton
import triton.language as tl

@triton.jit
def resident_selected(q, k, v, qs, ks, head_ids, mask_bank, numer, peak, mass,
                   TOTAL_Q: tl.constexpr, TOTAL_K: tl.constexpr, W: tl.constexpr,
                   FIRST, SPLITS: tl.constexpr, SPLIT_START, LOCAL_K: tl.constexpr,
                   BQ: tl.constexpr, BK: tl.constexpr, TAIL: tl.constexpr,
                   PV_TRANSPOSED: tl.constexpr, PACKED: tl.constexpr):
    lane = tl.program_id(1)
    h = tl.load(head_ids + lane).to(tl.int32)
    kv = h // 8
    qb = tl.program_id(0)
    seg = tl.program_id(2) + SPLIT_START
    row = qb * BQ
    col = seg * BK
    a = tl.load(tl.make_block_ptr(q + h * TOTAL_Q * 128, (TOTAL_Q, 128), (128, 1),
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
    stat_off = (lane * SPLITS + seg) * W + row
    tl.store(peak + stat_off + qr, anchor)
    tl.store(mass + stat_off + qr, tl.sum(p, axis=0))
    vt = tl.load(tl.make_block_ptr(v + kv * 128 * TOTAL_K, (128, TOTAL_K), (TOTAL_K, 1),
                                    (0, col), (128, BK), (1, 0)))
    if PV_TRANSPOSED:
        y = tl.trans(tl.dot(tl.trans(p.to(tl.bfloat16)), tl.trans(vt), out_dtype=tl.float32))
    else:
        y = tl.dot(vt, p.to(tl.bfloat16), out_dtype=tl.float32)
    if PACKED:
        ob = tl.make_block_ptr(numer + lane * W * SPLITS * 128, (W, SPLITS * 128),
                              (SPLITS * 128, 1), (row, seg * 128), (BQ, 128), (1, 0))
        tl.store(ob, tl.trans(y))
    else:
        ob = tl.make_block_ptr(numer + (lane * SPLITS + seg) * 128 * W, (128, W),
                               (W, 1), (0, row), (128, BQ), (1, 0))
        tl.store(ob, y)


@triton.jit
def combine_repaired(numer,weight,head_ids,out,W:tl.constexpr,FIRST,
                    SPLITS:tl.constexpr,CHUNK:tl.constexpr):
    lane=tl.program_id(1)
    head=tl.load(head_ids+lane).to(tl.int32)
    indices=tl.program_id(0)*CHUNK+tl.arange(0,CHUNK)
    row=indices//128
    channel=indices%128
    stat=(lane*W+row)*SPLITS
    accum=tl.zeros((CHUNK,),tl.float32)
    for s in range(SPLITS):
        x=tl.load(numer+(stat+s)*128+channel)
        w=tl.load(weight+stat+s)
        accum+=x*w
    tl.store(out+((FIRST+row)*32+head)*128+channel,accum)


def build(q,k,v,qs,ks,bq,bk,win,plan,output):
    heads,nq,width=q.shape
    nk=k.size(1)
    assert heads==32 and width==128 and nq%win==nk%bk==win%bq==win%bk==0
    assert (nk-nq)%bk==0 and plan
    max_heads=max(len(group) for _,group in plan)
    assert max_heads and all(len(set(group))==len(group) and all(0<=h<heads for h in group) for _,group in plan)
    work=[(start,len(group),torch.tensor(group,device=q.device,dtype=torch.int32)) for start,group in plan]
    query_steps=(qs*160000.0).contiguous()
    value=v.transpose(1,2).contiguous()
    split_cap=nk//bk
    partial=torch.empty((max_heads,win,split_cap,128),device=q.device,dtype=torch.float32)
    peaks=torch.empty((max_heads,split_cap,win),device=q.device,dtype=torch.float32)
    masses=torch.empty_like(peaks)
    qpos=torch.arange(win,device=q.device).view(win//bq,1,1,bq)
    kpos=torch.arange(win,device=q.device).view(1,win//bk,bk,1)
    mask=(kpos<=qpos).reshape(-1,bk,bq).float()
    mask_bank=torch.cat((torch.ones_like(mask[:1]),mask),dim=0).contiguous()
    opts=dict(exp_range="-72:48",isCloseMemoryAsync=True,num_stages=1,enable_fp_fusion=False)

    def repair():
        for first,count,ids in work:
            left=(nk-nq+first)//bk
            active=left+win//bk
            if left:
                resident_selected[(win//bq,count,left)](
                    q,k,value,query_steps,ks,ids,mask_bank,partial,peaks,masses,
                    nq,nk,win,first,active,0,win//bk,bq,bk,False,True,True,**opts)
            resident_selected[(win//bq,count,win//bk)](
                q,k,value,query_steps,ks,ids,mask_bank,partial,peaks,masses,
                nq,nk,win,first,active,left,win//bk,bq,bk,True,True,True,**opts)
            peak=peaks.reshape(-1)[:count*active*win].view(count,active,win)
            mass=masses.reshape(-1)[:count*active*win].view_as(peak)
            factor=(peak-peak.amax(dim=1,keepdim=True)).exp()
            factor=factor/(factor*mass).sum(dim=1,keepdim=True).clamp_min(1.e-20)
            combine_repaired[(win*128//4096,count)](
                partial,factor.transpose(1,2).contiguous(),ids,output,win,first,active,4096,
                enable_fp_fusion=False)
    return repair
