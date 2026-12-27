"""Single-op MATE FP16 A/B. The primary boundary includes in-request KV stores."""
import argparse
from pathlib import Path
import json
import os
import torch

from graph import capture_graph, native, read, time_graphs
from runtime import Workspace
from seal import verify, paths
from trial import diff
from backends.mthreads_s5000.prefill_qkv import quantize_prefill_qkv
from vllm_musa.v1.attention.backends.fa_utils import (
    flash_attn_varlen_func, get_scheduler_metadata, reshape_and_cache_flash,
)


def one(directory, case, layer, ctx, repeats, save=None, projected=False, guard=None, writer=None, previous=None, same_writer=False, prefix_budget=False):
    q,k,v,pt,lengths,offsets,ctx,scale = data = read(ctx,layer)
    dev = q.codes.device
    slot = torch.arange(ctx-8192,ctx,device=dev,dtype=torch.long)
    slot = (pt[0].index_select(0,slot//64).long()*64+slot%64).contiguous()
    # The handoff captures model codes and scales, not unrounded projection values.
    # Reconstruct a common BF16 post-RoPE block. The FP16 baseline converts
    # tiny values to its narrower exponent range before timing. Both arms
    # receive the same source sequence and slots. See layers66 for the audit.
    q0 = (q.codes.float()*q.scales[...,None]).bfloat16().contiguous()
    fk,fv = [(x.codes.float()*x.scales[...,None]).half().contiguous() for x in (k,v)]
    k0,v0 = [(x.codes.float()*x.scales[...,None]).contiguous().flatten(0,1).index_select(0,slot).bfloat16()
             for x in (k,v)]
    if projected:
        from projected import prepare
        q0,k0,v0,fk,fv,fused=prepare(data)(layer)
    fq = q0.half()
    k16,v16=k0.half(),v0.half()
    ones=torch.ones(1,device=dev)
    sched = get_scheduler_metadata(batch_size=1,max_seqlen_q=8192,max_seqlen_k=ctx,num_heads_q=32,
                    num_heads_kv=4,headdim=128,cache_seqlens=lengths,qkv_dtype=torch.float16,
                    cu_seqlens_q=offsets,page_size=64,causal=True,window_size=(-1,-1),num_splits=0)
    fout=torch.empty_like(fq)
    base=torch.empty_like(q0)
    low=torch.empty_like(base)
    impl=Workspace
    if prefix_budget:
        from prefix51 import Budget
        assert layer in (26,47) and projected and previous==directory and same_writer
        impl=Budget
    ws=impl(data,directory/"candidate.so",paths(directory)[1]/"candidate.so",
                 case["variant"],case["block"],case["cols"])

    def vendor_write():
        reshape_and_cache_flash(k16,v16,fk,fv,slot,"auto",ones,ones)

    def vendor():
        vendor_write()
        flash_attn_varlen_func(q=fq,k=fk,v=fv,out=fout,cu_seqlens_q=offsets,max_seqlen_q=8192,
                               seqused_k=lengths,max_seqlen_k=ctx,block_table=pt,
                               softmax_scale=scale,causal=True,scheduler_metadata=sched,num_splits=0)
        return fout

    def encode():
        encoded = quantize_prefill_qkv(q0,k0,v0,slot,k,v,rows=32,warps=8,head_major_v=True)
        assert encoded is not None
        return encoded

    def original():
        assert native.prefill_paged_attention(encode(),k,v,pt,lengths,offsets,base,ctx,scale)
        return base

    def quantized():
        ws.q=encode()
        return ws.run(low)

    ops = dict(mate_fp16=vendor, frozen=original, candidate=quantized)
    if guard:
        import fp_seal
        from float_path import FloatWorkspace
        proof=fp_seal.verify(guard)
        control=FloatWorkspace(data,*(p/"candidate.so" for p in fp_seal.paths(guard,proof)))
        flot=torch.empty_like(base)
        def matched():
            control.q=encode()
            return control.run(flot)
        ops["matched"]=matched
    for op in ops.values():
        expected=op().clone()
        g,z=capture_graph(torch.musa,op)
        z.fill_(float("nan"))
        g.replay()
        assert torch.equal(z,expected) and torch.isfinite(z).all()
    assert torch.equal(fk.flatten(0,1).index_select(0,slot),k16)
    assert torch.equal(fv.flatten(0,1).index_select(0,slot),v16)
    times=time_graphs(ops,repeats,5)
    med=times["median_ms"]
    # Separate outputs, never read a buffer after a different arm has overwritten it.
    original()
    quantized()
    if guard:
        matched()
    extra={}
    if projected:
        a,b,c=[torch.empty_like(base) for _ in range(3)]
        def production():
            ws.q=fused()
            return ws.run(a)
        def archive():
            assert native.prefill_paged_attention(fused(),k,v,pt,lengths,offsets,b,ctx,scale)
            return b
        def matched_raw():
            control.q=fused()
            return control.run(c)
        prod=dict(frozen=archive,candidate=production)
        if guard:
            prod["matched"]=matched_raw
        if writer is not None:
            from ingress_check import attach,load
            from ingress_seal import proof as writer_proof
            extra['writer_sha256']=writer_proof(writer)['writer']
            fn,_=load(writer/'writer.so')
            snap=torch.load(f'/fixtures/prefill-kv{ctx}-layer{layer}.pt',weights_only=True,map_location='cpu')
            launch=attach(data,snap,fn)
            ids=pt[0,:ctx//64].long()
            launch()
            for x,key in ((k,"k"),(v,"v")):
                assert torch.equal(x.codes.index_select(0,ids).cpu(),snap[key]),key
                assert torch.equal(x.scales.index_select(0,ids).cpu(),snap[key+"_scale"]),key
            fused_q=fused()
            assert torch.equal(q.codes,fused_q.codes) and torch.equal(q.scales,fused_q.scales)
            # Capture the same 16K calibration as in production, without
            # charging its cost twice at 24K and 32K. Retain a cold arm too.
            prev=None
            if ctx>16384:
                old=impl(read(16384,layer),directory/"candidate.so",
                              paths(directory)[1]/"candidate.so",case["variant"],case["block"],case["cols"])
                old.calibrate()
                prev=old.meta.clone()
                ws.calibrate()
                assert torch.equal(prev,ws.meta)
            def joint():
                launch()
                ws.q=q
                return ws.run(a,prev)
            def joint_fp():
                launch()
                control.q=q
                return control.run(c)
            cold=production().clone()
            assert torch.equal(cold,joint())
            prod["candidate"]=joint
            prod["matched"]=joint_fp
            if previous:
                last=verify(previous)
                old_ws=Workspace(data,previous/"candidate.so",paths(previous)[1]/"candidate.so",
                                 last["variant"],last["block"],last["cols"])
                old_meta=prev
                if prev is not None and prefix_budget:
                    old_ws.calibrate()
                    old_meta=old_ws.meta.clone()
                out_previous=torch.empty_like(a)
                def original_three():
                    if same_writer:
                        launch()
                        old_ws.q=q
                    else:
                        old_ws.q=fused()
                    return old_ws.run(out_previous,old_meta)
                prod["previous"]=original_three
                extra["prior_proof"]=last
        for op in prod.values():
            expected=op().clone()
            g,z=capture_graph(torch.musa,op)
            z.fill_(float("nan"))
            g.replay()
            assert torch.equal(z,expected) and torch.isfinite(z).all()
        extra["from_projection"]=dict(writer_bit_exact=True,**time_graphs(prod,repeats,5),
                                      algo_l2=diff(a,b))
        if previous:
            extra["from_projection"]["previous_l2"]=diff(a,out_previous)
        if guard:
            extra["from_projection"]["matched_l2"]=diff(c,b)
            extra["from_projection"]["vs_matched_l2"]=diff(a,c)
        print("from raw projection",extra["from_projection"]["median_ms"])
    if guard:
        extra.update(matched_l2=diff(flot,base),vs_matched_l2=diff(low,flot))
    if save is not None:
        save.mkdir(exist_ok=True,parents=True)
        torch.save(low.cpu(),save/(case["variant"]+".pt"))
        if projected:
            torch.save({key:x.cpu().clone() for key,x in zip(("q","k","v"),(q0,k0,v0))},save/"post.pt")
            raw=save/"writer"
            raw.mkdir(exist_ok=True)
            torch.save(a.cpu(),raw/(case["variant"]+".pt"))
            if guard:
                torch.save(c.cpu(),raw/(proof["variant"]+".pt"))
    record=dict(context=ctx,layer=layer,**times,**extra,algo_l2=diff(low,base),
                speedup_vendor=med["mate_fp16"]/med["candidate"],
                speedup_frozen=med["frozen"]/med["candidate"])
    print(ctx,layer,med,"speedup",record["speedup_vendor"],"algo",record["algo_l2"])
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--repeats",type=int,default=31)
    p.add_argument("--save",type=Path)
    p.add_argument("--all",action="store_true")
    p.add_argument("--projected",action="store_true")
    p.add_argument("--guard",type=Path)
    p.add_argument("--writer",type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--prefix-budget",action="store_true")
    p.add_argument("--same-writer",action="store_true")
    p.add_argument("--layer",type=int,default=47)
    a=p.parse_args()
    assert not a.same_writer or a.previous
    assert not a.previous or a.writer
    assert not a.writer or (a.projected and a.guard)
    report=verify(a.directory)
    results=dict(gpu=os.environ["PV_GPU"],proof=report,measurements=[],
                 inputs="reconstructed post-RoPE 8192 QKV/dequantized history",
                 includes="QKV coding, KV stores, calibration, staging, history/FP16 guard, output")
    if a.prefix_budget:
        from graph import digest
        results["budget_calibrator"]=digest(Path(__file__).with_name("prefix51.py"))
    if a.same_writer:
        results["same_writer"]=True
    if a.guard:
        import fp_seal
        results["guard"]=fp_seal.verify(a.guard)
    if a.projected:
        results["inputs"]="actual post-RoPE from unrounded model projection, official QK norm and RoPE"
        results["from_projection"]="separate arms from raw model QKV, fused writer checked against vLLM"
    tasks = [(a.layer,32768)]
    if a.all and a.projected:
        tasks.extend([(26,16384),(26,24576),(26,32768)])
    elif a.all:
        tasks.extend([(23,16384),(23,24576),(23,32768),(0,32768)])
    for layer,ctx in tasks:
        results["measurements"].append(one(a.directory,report,layer,ctx,a.repeats,
                                           a.save if (layer,ctx)==(a.layer,32768) else None,a.projected,a.guard,a.writer,a.previous,a.same_writer,a.prefix_budget))
        a.out.write_text(json.dumps(results,indent=2,allow_nan=False))
