"""Compare K640 groupings with a single SHA on complete real operands.

Use identical page-ordered inputs and 224 paired tasks. A disabled arm
zeros the budget, retaining the corresponding physical permutation. A native
guard and the original inverse indexed guard must agree on the candidate.
"""
from pathlib import Path
import os
import argparse
import json
import hashlib
from math import sqrt
import torch
from probe_history import setup,full,SYMBOL,NATIVE,STEM,_mixed_launch,SdnnKernel,measure
from bank_replay import delta,grouped,_select_repairs_vectorized
from pv_features import pairing,layer_budget,POLICY,recent_layer
from pv_caps import BY_PLAN,HEAD_PAIRS


def compare(folder,i,kernel,time_all):
    layer=i%48
    raw=torch.load(folder/f"tail-layer-{i}.pt",map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(raw[key].cuda() for key in ("q","k","v","qs","ks"))
    n=k.shape[1]
    assert n==8192*(i//48+1)
    special=bool(pairing(layer,n))
    hook={}
    old=full._native_kernel
    def build(tag):
        def wrapper(name,d):
            if name!=NATIVE:
                return old(name,d)
            def launch(*args,clusters,cores):
                if tag=="flat" and tag not in hook:
                    args[-1][8:].zero_()
                hook[tag]=(args[6],args[7],args[9],args[-1])
                kernel(*args,clusters=clusters,cores=cores)
            return _mixed_launch(launch,d,n,224)
        full._native_kernel=wrapper
        y=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
        flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
        try:
            fn=full.build_compact(q,k,v,qs,ks,y,flags,SYMBOL,certified_v_gain=True,
                                  layer=layer,allow_pairing=tag=="pairs",refine_peak=recent_layer(layer,n))
        finally:
            full._native_kernel=old
        return fn,y,flags
    controls=[(tag,build(tag)) for tag in (("flat","pairs") if special else ("flat",))]
    results={}
    calls={}
    reference={}
    layout={}
    scratch=0x7fc13579
    for tag,(op,output,flags) in controls:
        ready,mac,guard,_,finish=op.stages
        x=ready(prepare=True)
        mac(x)
        num,mass,peak,control=hook[tag]
        assert control.shape==(12,)
        idx=x[3].cpu().long().flatten()
        assert torch.equal(idx.sort().values,torch.arange(262144))
        layout[tag]=x[2].cpu().flatten()[idx]
        policy=layer_budget(layer)
        baseline=BY_PLAN[12 if POLICY==14 else 8]
        budgets=([0]*4,[min(8,f) for f in baseline[layer]]) if tag=="flat" else ([1<<20]*4,policy)
        for mode,budget in zip(("fp","int"),budgets):
            label=tag+"_"+mode
            code=torch.tensor(budget,dtype=control.dtype,device=q.device)
            def launch(key=code,params=control,main=mac,args=x):
                params[8:].copy_(key)
                main(args)
            for data in (num,mass,peak):
                data.view(torch.int32).fill_(scratch)
            flags.fill_(-1)
            output.fill_(float("nan"))
            launch()
            guard(x)
            finish(x)
            bits=flags.cpu()
            assert (bits>=0).all()
            guard(x,frozen=True)
            assert torch.equal(bits,flags.cpu()),(i,label,"guard")
            for data in (num,mass,peak):
                assert not (data.cpu().view(torch.int32)==scratch).any()
            plan=_select_repairs_vectorized(bits)
            repair=grouped(q,k,v,qs,ks,plan,output,bucketed=True) if plan else None
            if repair:
                repair()
            y=output.cpu()
            assert y.isfinite().all()
            if mode=="fp":
                reference[tag]=y
            def end(body=launch,gate=guard,last=finish,args=x,r=repair):
                body()
                gate(args)
                last(args)
                if r: r()
            def all_steps(first=ready,last=end):
                first(prepare=True)
                last()
            calls[label+"_main"]=launch
            calls[label+"_finish"]=end
            if time_all:
                calls[label+"_all"]=all_steps
            results[label]=dict(repairs=sum(len(v) for _,v in plan),
              exact_vs_flat=torch.equal(y,reference["flat"]),
              local=delta(y,reference[tag]),flat=delta(y,reference["flat"]))
    if not special:
        return results
    results["same_centers"]=torch.equal(layout["flat"],layout["pairs"])
    # Timing alternates all graphs. The same metadata copy belongs to every arm.
    if time_all:
        results["timing"]=measure(calls)
    print("PAIR_CHECK",i,results["same_centers"],
          [round(100.*sqrt(r["local"][0]/r["local"][1]),4) for r in (results["flat_int"],results["pairs_int"])],
          results["pairs_fp"]["exact_vs_flat"],
          [(name,round(rec["ms"],4)) for name,rec in results.get("timing",{}).items() if name.endswith("_all")],flush=True)
    return results


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--sample",type=int,nargs="+")
    ap.add_argument("--clock",action="store_true")
    ap.add_argument("--all",action="store_true",help="Check unchanged layers against zero budget too")
    a=ap.parse_args()
    setup()
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    full.DIRECT_NORMALIZE_MODE="direct"
    op=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    result=dict(sha=hashlib.sha256(op.blob).hexdigest(),policy=POLICY,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        layers=range(96,192) if a.all else [b+i for b in (96,144) for i in sorted(HEAD_PAIRS[POLICY])]
        for idx in (a.sample or layers):
            result["rows"][idx]=compare(a.input,idx,op,a.clock)
            a.out.write_text(json.dumps(result,allow_nan=False)+"\n")
