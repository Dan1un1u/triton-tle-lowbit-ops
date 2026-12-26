"""Compare different PV formats on the same chunk and identical raw QKV, including current writes."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

import torch
import fp_seal
from float_path import FloatWorkspace
from graph import read, capture_graph, time_graphs
from projected import prepare
from runtime import Workspace
from trial import check_build, diff
from backends.mthreads_s5000.prefill_qkv import quantize_prefill_qkv


def measure(a,layer,ctx):
    data=read(ctx,layer)
    q,k,v,pt,*_=data
    dev=q.codes.device
    slots=torch.arange(ctx-8192,ctx,device=dev,dtype=torch.long)
    slots=(pt[0].index_select(0,slots//64).long()*64+slots%64).contiguous()
    query,key,value,*_=prepare(data)(layer)
    ops={}
    meta={}
    for name in a.names:
        hist=a.directory/name
        fp=name.startswith("fp-")
        tail=a.directory/("fp14-g0x0" if fp else "epi14-g1x0")
        if fp:
            proof=fp_seal.verify(hist)
            assert fp_seal.paths(hist,proof)[1]==tail
        lib=(hist/"candidate.so",tail/"candidate.so")
        ws=FloatWorkspace(data,*lib) if fp else Workspace(data,*lib,name)
        out=torch.empty_like(query)
        def full(w=ws,y=out):
            w.q=quantize_prefill_qkv(query,key,value,slots,k,v,rows=32,warps=8,head_major_v=True)
            assert w.q is not None
            return w.run(y)
        expected=full().cpu()
        if fp:
            ref=expected
        assert torch.isfinite(expected).all()
        if name==a.save_name and layer==47 and ctx==32768:
            # The model's fused projection writer and the standalone BF16
            # post-RoPE input are different numerical boundaries.
            target=a.output.with_suffix(".tensors")
            target.mkdir(exist_ok=False)
            torch.save(expected,target/(name+".pt"))
            torch.save({label:x.cpu().clone() for label,x in zip(("q","k","v"),(query,key,value))},target/"post.pt")
        g,_=capture_graph(torch.musa,full)
        for i in range(a.stress):
            out.fill_(float('nan'))
            ws.state.fill_(i-4.)
            if not fp:
                ws.meta.fill_(float('nan'))
            g.replay()
            assert torch.equal(expected,out.cpu()),(name,i)
        h=ws.parts[0][0]
        info=(ctypes.c_int*5)()
        occ=ctypes.c_int()
        assert h.flagos_native_resources(info)==h.flagos_native_occupancy(ctypes.byref(occ))==0
        res=[*info,occ.value]
        meta[name]=dict(l2_vs_matched=diff(expected,ref),resources=res,
            digest=hashlib.sha256(expected.view(torch.uint8).numpy()).hexdigest(),
            builds=[check_build(d) for d in (hist,tail)])
        print(layer,ctx,name,meta[name]["l2_vs_matched"],res,flush=True)
        ops[name]=full
        if a.split:
            ops[name+".history"]=lambda w=ws,y=out:w.launch(0,y)
            ops[name+".stage"]=ws.stage
            ops[name+".tail"]=lambda w=ws,y=out:w.launch(1,y)
            if not fp:
                ops[name+".cal"]=ws.calibrate
    result=time_graphs(ops,a.repeats,4)
    print("medians",[round(result["median_ms"][n],4) for n in a.names],flush=True)
    return dict(layer=layer,context=ctx,details=meta,stress=a.stress,**result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("names",nargs="+")
    p.add_argument("--repeats",type=int,default=31)
    p.add_argument("--stress",type=int,default=6)
    p.add_argument("--split",action="store_true")
    p.add_argument("--all",action="store_true")
    p.add_argument("--save-name",help="Save a local copy for the post-RoPE reference")
    a=p.parse_args()
    assert a.names[0].startswith("fp-") and len(set(a.names))==len(a.names)
    rows=[]
    for i,n in [(47,32768)]+([(26,k*8192) for k in (2,3,4)] if a.all else []):
        rows.append(measure(a,i,n))
        a.output.write_text(json.dumps(dict(gpu=os.environ["PV_GPU"],cases=rows),allow_nan=False,indent=2))
