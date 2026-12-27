"""Complete operator boundary on a fixed real 32K prompt, all 48 layers.

Time MATE FP16 by both routes. Restore the 16K calibration for later chunks.
FP16-protected layers run the exact matched code, so do not time it twice.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import torch
from graph import read,capture_graph,time_graphs
from projected import prepare
import fp_seal
import seal
from float_path import FloatWorkspace
from v_policy import WIDE,ZeroCenter
from headroom import Scaled
from runtime import Workspace
from prefix51 import Budget
from vendor_ab import (quantize_prefill_qkv,flash_attn_varlen_func,diff,
                       reshape_and_cache_flash,get_scheduler_metadata)


def op(layer,ctx,pv,fp,old,proof,n,legacy):
    if legacy:
        encode=quantize_prefill_qkv
    else:
        from post_writer68 import quantize_post
        encode=quantize_post
    src=read(ctx,layer)
    q,k,v,table,lens,off,_,scale=src
    dev=q.codes.device
    fppaths=[p/"candidate.so" for p in fp_seal.paths(fp,proof["fp16"])]
    pvpaths=[p/"candidate.so" for p in seal.paths(pv)]
    active=ctx>8192 and layer not in (4,14,45)
    q0,k0,v0,ck,cv,_=prepare(src)(layer)
    ids=table[0,:ctx//64].long().contiguous()
    pos=torch.arange(ctx-8192,ctx,dtype=torch.long,device=dev)
    slots=(ids.index_select(0,pos//64)*64+pos%64).contiguous()
    ones=torch.ones(1,device=dev)
    cu_k=torch.tensor([0,ctx],device=dev,dtype=torch.int32)
    query,key,value=(z.half() for z in (q0,k0,v0))
    # FP16 has more fraction bits than BF16 but a narrower exponent.
    # Track conversion of tiny carrier inputs separately from both PV errors.
    cast={}
    for name,before,after in (("q",q0,query),("k",k0,key),("v",v0,value)):
        assert torch.isfinite(after).all() and torch.isfinite(before).all()
        change=before!=after.bfloat16()
        peak=float(torch.where(change,before.abs(),0.).max())
        assert peak<=2.**-14, (name,layer,ctx,peak)
        cast[name]=dict(count=int(change.sum()),elements=before.numel(),peak=peak,
                        zero=int((change & (after==0)).sum()),
                        l2=diff(after,before))
    sched=get_scheduler_metadata(batch_size=1,max_seqlen_q=8192,max_seqlen_k=ctx,
            num_heads_q=32,num_heads_kv=4,headdim=128,cache_seqlens=lens,qkv_dtype=torch.float16,
            cu_seqlens_q=off,page_size=64,causal=True,window_size=(-1,-1),num_splits=0)
    def vendor(gather):
        y=torch.empty_like(query)
        def run():
            reshape_and_cache_flash(key,value,ck,cv,slots,"auto",ones,ones)
            if gather:
                kk=ck.index_select(0,ids).view(ctx,4,128)
                vv=cv.index_select(0,ids).view(ctx,4,128)
                flash_attn_varlen_func(q=query,k=kk,v=vv,out=y,cu_seqlens_q=off,
                    max_seqlen_q=8192,cu_seqlens_k=cu_k,max_seqlen_k=ctx,
                    softmax_scale=scale,causal=True,num_splits=0)
            else:
                flash_attn_varlen_func(q=query,k=ck,v=cv,out=y,cu_seqlens_q=off,
                    max_seqlen_q=8192,seqused_k=lens,max_seqlen_k=ctx,block_table=table,
                    softmax_scale=scale,causal=True,scheduler_metadata=sched,num_splits=0)
            return y
        return run
    if not legacy:
        # Same input codes and scales as the fused model writer. The test
        # record comes from the actual vLLM path via prepare(), above.
        touched=ids[-128:]
        c0=[a.index_select(0,touched) for t in (k,v) for a in (t.codes,t.scales)]
        for t in (k,v):
            t.codes.index_fill_(0,touched,-128)
            t.scales.index_fill_(0,touched,-1.)
        encoded=encode(q0,k0,v0,slots,k,v,rows=32,warps=8,head_major_v=True)
        assert encoded is not None
        assert torch.equal(encoded.codes,q.codes) and torch.equal(encoded.scales,q.scales),(layer,ctx,"query")
        c1=[a.index_select(0,touched) for t in (k,v) for a in (t.codes,t.scales)]
        assert all(torch.equal(a,b) for a,b in zip(c0,c1)),(layer,ctx,"cache")
        del c0,c1,encoded
    def research(name):
        y=torch.empty_like(q0)
        if name=="matched":
            ws=FloatWorkspace(src,*fppaths)
        else:
            cls=Budget if name=="r51" else ZeroCenter if layer==0 else Scaled if layer in WIDE else Workspace
            info=proof["pv"]
            ws=cls(src,*pvpaths,info["variant"],info["block"],info["cols"])
            if cls is Scaled:
                ws.factor=16
            if cls is Budget:
                ws.zero=(layer==0)
            ws.calibrate()
            if ctx==16384:
                old[name]=ws.meta.clone()
            else:
                assert torch.equal(old[name],ws.meta), (layer,ctx,name)
        def run():
            ws.q=encode(q0,k0,v0,slots,k,v,rows=32,warps=8,head_major_v=True)
            assert ws.q is not None
            if name=="matched" or ctx==16384 or name=="r44_cold":
                return ws.run(y)
            return ws.run(y,old[name])
        return run
    ops={"fp16_gather":vendor(True),"fp16_paged":vendor(False),"matched":research("matched")}
    if active:
        ops["r44"]=research("r44")
        ops["r51"]=research("r51")
        if ctx>16384:
            old["r44_cold"]=old["r44"]
            ops["r44_cold"]=research("r44_cold")
    ref=ops["fp16_gather"]().clone()
    assert torch.isfinite(ref).all()
    out={}
    l2={}
    for name,fn in ops.items():
        expect=fn().clone()
        g,y=capture_graph(torch.musa,fn)
        y.fill_(float("nan"))
        g.replay()
        assert torch.equal(expect,y) and torch.isfinite(y).all(),(layer,ctx,name)
        if name in ("r44","r51","r44_cold","matched"):
            assert y.shape==(8192,32,128) and y.dtype==torch.bfloat16
            out[name]=hashlib.sha256(y.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
        if name=="matched":
            matched=expect
        if name=="fp16_paged":
            assert diff(y,ref)<.01, (layer,ctx,name)
        if not name.startswith("fp16"):
            l2[name]=diff(y,matched)
        del g,y,expect
    if "r44_cold" in ops:
        assert out["r44"]==out["r44_cold"]
        del old["r44_cold"]
    # Include every conversion in each run. Both sides start with post-RoPE
    # QKV in their own carrier dtype. Only MATE's paged route uses metadata.
    results=time_graphs(ops,n,6)
    record=dict(layer=layer,context=ctx,fp8=active,carrier=cast,digests=out,vs_matched_l2=l2,**results)
    print(layer,ctx,"FP8" if active else "FP16",results["median_ms"],flush=True)
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("pv",type=Path)
    p.add_argument("fp",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--repeats",type=int,default=60)
    p.add_argument("--legacy",action="store_true",help="Audit the archived tl.div_rn code path")
    args=p.parse_args()
    assert __debug__ and args.repeats>=30 and args.repeats%60==0
    assert not args.out.exists()
    proof=dict(pv=seal.verify(args.pv),fp16=fp_seal.verify(args.fp))
    z=dict(board=os.environ["PV_GPU"],trials=args.repeats,warmup=6,
           proof=proof,calibrator=hashlib.sha256(Path("prefix51.py").read_bytes()).hexdigest(),cases=[])
    if not args.legacy:
        z["post_encoder"]=hashlib.sha256(Path("post_writer68.py").read_bytes()).hexdigest()
    for layer in range(48):
        previous={}
        for ctx in (8192,16384,24576,32768):
            z["cases"].append(op(layer,ctx,args.pv,args.fp,previous,proof,args.repeats,args.legacy))
            torch.musa.synchronize()
            gc.collect()
        args.out.write_text(json.dumps(z,allow_nan=False))
