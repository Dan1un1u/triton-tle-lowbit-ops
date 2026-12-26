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


def one(directory, case, layer, ctx, repeats, save=None):
    q,k,v,pt,lengths,offsets,ctx,scale = data = read(ctx,layer)
    dev = q.codes.device
    slot = torch.arange(ctx-8192,ctx,device=dev,dtype=torch.long)
    slot = (pt[0].index_select(0,slot//64).long()*64+slot%64).contiguous()
    # The handoff captures model codes and scales, not unrounded projection values.
    # Reconstruct a single common BF16 post-RoPE block. FP16 can represent these
    # finite BF16 inputs exactly. Both arms receive the same sequence and slots.
    q0 = (q.codes.float()*q.scales[...,None]).bfloat16().contiguous()
    fk,fv = [(x.codes.float()*x.scales[...,None]).half().contiguous() for x in (k,v)]
    k0,v0 = [(x.codes.float()*x.scales[...,None]).contiguous().flatten(0,1).index_select(0,slot).bfloat16()
             for x in (k,v)]
    fq = q0.half()
    k16,v16=k0.half(),v0.half()
    ones=torch.ones(1,device=dev)
    sched = get_scheduler_metadata(batch_size=1,max_seqlen_q=8192,max_seqlen_k=ctx,num_heads_q=32,
                    num_heads_kv=4,headdim=128,cache_seqlens=lengths,qkv_dtype=torch.float16,
                    cu_seqlens_q=offsets,page_size=64,causal=True,window_size=(-1,-1),num_splits=0)
    fout=torch.empty_like(fq)
    base=torch.empty_like(q0)
    low=torch.empty_like(base)
    ws=Workspace(data,directory/"candidate.so",paths(directory)[1]/"candidate.so",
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
    if save is not None:
        save.mkdir(exist_ok=True,parents=True)
        torch.save(low.cpu(),save/(case["variant"]+".pt"))
    record=dict(context=ctx,layer=layer,**times,algo_l2=diff(low,base),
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
    a=p.parse_args()
    report=verify(a.directory)
    results=dict(gpu=os.environ["PV_GPU"],proof=report,measurements=[],
                 inputs="reconstructed post-RoPE 8192 QKV/dequantized history",
                 includes="QKV coding, KV stores, calibration, staging, history/FP16 guard, output")
    tasks = [(47,32768)]
    if a.all:
        tasks.extend([(23,16384),(23,24576),(23,32768),(0,32768)])
    for layer,ctx in tasks:
        results["measurements"].append(one(a.directory,report,layer,ctx,a.repeats,
                                           a.save if (layer,ctx)==(47,32768) else None))
        a.out.write_text(json.dumps(results,indent=2,allow_nan=False))
