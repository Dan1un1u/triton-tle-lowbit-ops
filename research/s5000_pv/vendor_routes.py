"""Audit official paged MATE plus a faster-path control with page gather charged.

Use the same physical INT8 history and post-RoPE common inputs as vendor_ab.
Carrier dtypes are FP16 in the acceptance baseline, BF16 is a diagnostic.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tempfile

import torch
from graph import capture_graph, read, time_graphs
from vendor_ab import (Workspace, quantize_prefill_qkv, flash_attn_varlen_func,
                       get_scheduler_metadata, reshape_and_cache_flash, verify, paths, diff)
from projected import prepare


def trace(op):
    torch.musa.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                             torch.profiler.ProfilerActivity.PrivateUse1]) as prof:
        op()
        torch.musa.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/"trace.json"
        prof.export_chrome_trace(str(out))
        events=json.loads(out.read_text())["traceEvents"]
        return [dict(name=x["name"],us=x["dur"]) for x in events if x.get("cat")=="kernel"]


def run(directory,repeats,check_reuse=False,audit_writer=False):
    encode=quantize_prefill_qkv
    if audit_writer:
        assert check_reuse and repeats%18==0
        from post_writer68 import quantize_post
        encode=quantize_post
    info=verify(directory)
    data=read(32768,47)
    q,k,v,pt,lens,off,ctx,scale=data
    dev=q.codes.device
    q0,k0,v0,fk,fv,_=prepare(data)(47)
    coords=torch.arange(ctx-8192,ctx,dtype=torch.long,device=dev)
    ids=pt[0,:ctx//64].long().contiguous()
    slots=(ids.index_select(0,coords//64)*64+coords%64).contiguous()
    ones=torch.ones(1,device=dev)
    cu_k=torch.tensor([0,ctx],device=dev,dtype=torch.int32)
    ws=Workspace(data,directory/"candidate.so",paths(directory)[1]/"candidate.so",
                 info["variant"],info["block"],info["cols"])
    out=torch.empty_like(q0)
    def candidate(writer=encode):
        ws.q=writer(q0,k0,v0,slots,k,v,rows=32,warps=8,head_major_v=True)
        assert ws.q is not None
        return ws.run(out)

    if audit_writer:
        current=ids[-128:]
        pairs=[(cache.codes,cache.scales) for cache in (k,v)]
        stored=[t.index_select(0,current) for pair in pairs for t in pair]
        for codes,scales in pairs:
            codes.index_fill_(0,current,-128)
            scales.index_fill_(0,current,-1.)
        encoded=encode(q0,k0,v0,slots,k,v,rows=32,warps=8,head_major_v=True)
        assert torch.equal(q.codes,encoded.codes) and torch.equal(q.scales,encoded.scales)
        uploaded=[t.index_select(0,current) for pair in pairs for t in pair]
        assert all(torch.equal(a,b) for a,b in zip(stored,uploaded))
        del stored,uploaded,encoded

    def arm(dtype,gather=False,aot=True):
        query,key,value=(z.to(dtype) for z in (q0,k0,v0))
        ck,cv=(z.to(dtype) for z in (fk,fv))
        y=torch.empty_like(query)
        sched=None
        if not gather and aot:
            sched=get_scheduler_metadata(batch_size=1,max_seqlen_q=8192,max_seqlen_k=ctx,num_heads_q=32,
                  num_heads_kv=4,headdim=128,cache_seqlens=lens,qkv_dtype=dtype,
                  cu_seqlens_q=off,page_size=64,causal=True,window_size=(-1,-1),num_splits=0)
        def execute():
            reshape_and_cache_flash(key,value,ck,cv,slots,"auto",ones,ones)
            if gather:
                k1=ck.index_select(0,ids).view(ctx,4,128)
                v1=cv.index_select(0,ids).view(ctx,4,128)
                flash_attn_varlen_func(q=query,k=k1,v=v1,out=y,cu_seqlens_q=off,
                    max_seqlen_q=8192,cu_seqlens_k=cu_k,max_seqlen_k=ctx,
                    softmax_scale=scale,causal=True,num_splits=0)
            else:
                flash_attn_varlen_func(q=query,k=ck,v=cv,out=y,cu_seqlens_q=off,
                    max_seqlen_q=8192,seqused_k=lens,max_seqlen_k=ctx,block_table=pt,
                    softmax_scale=scale,causal=True,scheduler_metadata=sched,num_splits=0)
            return y
        return execute

    ops={"fp16_paged":arm(torch.half),"fp16_paged_no_meta":arm(torch.half,aot=False),
         "bf16_paged":arm(torch.bfloat16),"fp16_gather":arm(torch.half,gather=True),
         "bf16_gather":arm(torch.bfloat16,gather=True),"pv":candidate}
    if check_reuse:
        prior=read(16384,47)
        oldv,oldtable=prior[2],prior[3]
        first=pt[0,:128].long()
        assert torch.equal(oldtable[0,:128],pt[0,:128])
        for attr in ("codes","scales"):
            assert torch.equal(getattr(oldv,attr).index_select(0,first),
                               getattr(v,attr).index_select(0,first))
        before=Workspace(prior,directory/"candidate.so",paths(directory)[1]/"candidate.so",
                         info["variant"],info["block"],info["cols"])
        before.calibrate()
        cached=before.meta.clone()
        reference=candidate().clone()
        assert torch.equal(cached,ws.meta)
        def reuse(writer=encode):
            ws.q=writer(q0,k0,v0,slots,k,v,rows=32,warps=8,head_major_v=True)
            assert ws.q is not None
            return ws.run(out,cached)
        assert torch.equal(reuse(),reference)
        ops["pv_reuse"]=reuse
        if audit_writer:
            ops["pv_legacy"]=lambda:candidate(quantize_prefill_qkv)
            ops["pv_legacy_reuse"]=lambda:reuse(quantize_prefill_qkv)
    ref=ops["fp16_paged"]().clone()
    diffs={}
    digests={}
    for name,op in ops.items():
        expected=op().clone()
        graph,y=capture_graph(torch.musa,op)
        y.fill_(float("nan"))
        graph.replay()
        assert torch.equal(y,expected) and torch.isfinite(y).all()
        diffs[name]=diff(y,ref)
        if audit_writer and name.startswith("pv"):
            digests[name]=hashlib.sha256(y.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
        if name.startswith("fp16"):
            assert diffs[name]<.01
        print(name,diffs[name],flush=True)
    result=time_graphs(ops,repeats,5)
    if audit_writer:
        assert digests["pv"]==digests["pv_reuse"]
        assert digests["pv_legacy"]==digests["pv_legacy_reuse"]
        result.update(post_encoder=hashlib.sha256(Path("post_writer68.py").read_bytes()).hexdigest(),
                      digests=digests)
    med=result["median_ms"]
    print(med,flush=True)
    # A separate traced iteration after timing, no graphs in the profiler.
    records={key:trace(fn) for key,fn in ops.items()}
    return dict(gpu=os.environ["PV_GPU"],context=ctx,layer=47,meta_reuse_checked=check_reuse,**result,
                speed={k:x/med["pv"] for k,x in med.items()},proof=info,
                l2_vs_fp16_including_qkv=diffs,diagnostic_traces=records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--repeats",type=int,default=41)
    p.add_argument("--reuse",action="store_true",help="Also benchmark real reuse, with the full calibration arm retained")
    p.add_argument("--audit-writer",action="store_true",help="Corrected operand rounding, same-prompt legacy control")
    a=p.parse_args()
    assert __debug__ and not a.out.exists()
    report=run(a.directory,a.repeats,a.reuse,a.audit_writer)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False))
