"""Compact repairs, packed across windows without changing the flagged rows."""
import torch
import triton
import triton.language as tl

from compact_sparse_repair import _prefill_mask_bank, copy_repaired


@triton.jit
def grouped_recompute(Q, K, V, QS, KS, Heads, Tiles, Masks, Num, Peak, Mass,
                      NQ:tl.constexpr, NK:tl.constexpr, HEAD:tl.constexpr, TOKEN:tl.constexpr,
                      SEGMENTS:tl.constexpr, BQ:tl.constexpr, BK:tl.constexpr):
    lane, seg = tl.program_id(1), tl.program_id(2)
    head = tl.load(Heads+lane).to(tl.int32)
    block = tl.load(Tiles+lane).to(tl.int32)
    q0 = block*BQ
    last = (NK-NQ+q0)//BK
    qcol = tl.arange(0,BQ)
    kcol = tl.arange(0,BK)
    d = tl.arange(0,128)
    b = (lane*SEGMENTS+seg)*BQ
    if seg > last:
        tl.store(Peak+b+qcol, tl.full((BQ,), -1.e30, tl.float32))
        tl.store(Mass+b+qcol, tl.full((BQ,), 0., tl.float32))
        tl.store(Num+(b+qcol[:,None])*128+d[None,:], tl.full((BQ,128),0.,tl.float32))
    else:
        h = head//8
        first = seg*BK
        a = tl.load(tl.make_block_ptr(Q+head*HEAD, (NQ,128),(TOKEN,1),(q0,0),(BQ,128),(1,0)))
        x = tl.load(tl.make_block_ptr(K+h*NK*128, (NK,128),(128,1),(first,0),(BK,128),(1,0)))
        qs = tl.load(QS+head*NQ+q0+qcol)
        ks = tl.load(KS+h*NK+first+kcol)
        raw = tl.dot(x,tl.trans(a),out_dtype=tl.int32)
        scaled = (raw.to(tl.float32)*qs[None,:])*ks[:,None]
        # One mask for each pair of partial tiles in a 512-row window.
        # All earlier segments use the all-visible mask at offset zero.
        if BK == 256:
            m = tl.where(seg==last, (block%4)*2+(block%4)//2+1, 0)
        else:
            m = tl.where(seg==last, (block%4)+1, 0)
        live = tl.load(tl.make_block_ptr(Masks+m*BK*BQ,(BK,BQ),(BQ,1),(0,0),(BK,BQ),(1,0)))
        score = scaled + (live-1.)*10000.
        peak = tl.max(score,axis=0)
        p = tl.exp(score-peak[None,:])*live
        tl.store(Peak+b+qcol,peak)
        tl.store(Mass+b+qcol,tl.sum(p,axis=0))
        v = tl.load(tl.make_block_ptr(V+h*NK*128,(NK,128),(128,1),(first,0),(BK,128),(1,0)))
        mat = tl.dot(tl.trans(p.to(tl.bfloat16)),v,out_dtype=tl.float32)
        tl.store(tl.make_block_ptr(Num+b*128,(BQ,128),(128,1),(0,0),(BQ,128),(1,0)),mat)


def grouped(q,k,v,qs,ks,plan,out,block=8192,*,bucketed=False, reduce_cols=None, inline=False, pre=0, probe=None, key_rows=256, thin=False):
    if reduce_cols is None:
        from pv_features import MERGE
        reduce_cols=128 if MERGE else 0
        if MERGE:
            # Precompute stable FP32 weights. One native vector row per
            # thread eliminates the full [splits,128,128] product buffer.
            assert bucketed and key_rows==256 and not inline and not thin
            pre=3
    nq,nk = q.size(1), k.size(1)
    assert nq==8192 and nk in (8192,16384,24576,32768)
    assert key_rows in (256,512) and (not thin or not reduce_cols)
    assert q.stride(2)==1 and v.is_contiguous() and k.is_contiguous()
    pairs = [(h,first//128+t) for first,tiles in plan for h,t in tiles]
    assert pairs and len(set(pairs))==len(pairs)
    assert all(0<=h<32 and 0<=t<64 for h,t in pairs)
    # ID storage is padded for pointer alignment. No padded tile is
    # recomputed or written to the output. Each (head,tile) is unique.
    extra = (-len(pairs)) % 8 if bucketed else 0
    indices = torch.tensor(tuple(zip(*(pairs+[(0,0)]*extra))),device=q.device,dtype=torch.int32)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    bank = _prefill_mask_bank(q.device,stream,128,key_rows,512)
    steps = (qs*160000.).contiguous()
    capacity = min(len(pairs),64)
    if bucketed:
        capacity = min(32,1 << (len(pairs).bit_length()-1))
    split = nk//key_rows
    nums = torch.empty((capacity,split,128,128),device=q.device,dtype=torch.bfloat16 if thin else torch.float32)
    peaks = torch.empty((capacity,split,128),device=q.device,dtype=torch.float32)
    masses = torch.empty_like(peaks)
    opts = dict(exp_range="-72:48",isCloseMemoryAsync=True,num_stages=1,enable_fp_fusion=False)

    def repair():
        start = 0
        while start < len(pairs):
            size = min(capacity,len(pairs)-start)
            if bucketed:
                size = 1 << (size.bit_length()-1)
            ids, tiles = indices[0,start:start+size], indices[1,start:start+size]
            start += size
            grouped_recompute[(1,size,split)](q,k,v,steps,ks,ids,tiles,bank,nums,peaks,masses,
                                              nq,nk,*q.stride()[:2],split,128,key_rows,**opts)
            if probe is not None:
                probe(size,ids,tiles,nums,peaks,masses)
            if reduce_cols:
                from pv_reduction import scatter
                scatter(size,ids,tiles,nums,peaks,masses,out,reduce_cols,inline,pre)
                continue
            p=peaks[:size]
            w=(p-p.amax(1,keepdim=True)).exp()
            w=w/(w*masses[:size]).sum(1,keepdim=True).clamp_min(1.e-20)
            y=(nums[:size]*w[...,None]).sum(1)
            copy_repaired[(128*128//block,size)](y,ids,tiles,out,128,0,block,True,enable_fp_fusion=False)
    return repair
