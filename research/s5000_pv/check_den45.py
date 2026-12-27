"""Compare the selected PV, real FP8-denominator probes and the matched FP16 on one graph device."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from graph import HISTORY, TAIL, capture_graph, read, time_graphs
from float_path import FloatWorkspace
from runtime import Workspace
from probe31 import describe, verified
from trial import check_build
import seal


def measure(a, layer, ctx):
    inputs = read(ctx, layer)
    def empty():
        return torch.empty_like(inputs[0].codes,dtype=torch.bfloat16)
    ref = FloatWorkspace(inputs,HISTORY,TAIL).run(empty()).float()
    norm = ref.square().sum()
    assert torch.isfinite(norm) and norm>0
    base = verified(inputs,a.history)
    fp = verified(inputs,a.guard)
    base.calibrate()
    meta = base.meta.clone()
    if layer in (4,14,22,23,24,25):
        meta[512:].mul_(16.)
    if layer == 0:
        meta[:512].zero_()
    records = {}
    ops = {}
    for name in ["fp16","float_sum",*a.flags]:
        if name=="fp16":
            ws=fp
        elif name=="float_sum":
            ws=base
        else:
            assert name.startswith("diagren")
            folder=a.history.parent/a.history.name.replace("-epi-",f"-{name}-epi-")
            check_build(folder)
            tail=seal.paths(a.history)[1]
            check_build(tail)
            ws=Workspace(inputs,folder/"candidate.so",tail/"candidate.so",folder.name,base.block,base.cols)
        out=empty()
        def run(v=ws, y=out):
            return v.run(y) if v is fp else v.run(y,meta)
        g,_=capture_graph(torch.musa,run)
        y=run().clone()
        record=describe(ws)
        nbad=int((~torch.isfinite(y)).sum())
        if nbad:
            assert name.startswith("diag")
            print("REJECT non-finite",name,layer,ctx,nbad,flush=True)
            records[name]=dict(record,rejected="nonfinite",count=nbad)
            continue
        record["algo_l2"]=float(torch.sqrt((y.float()-ref).square().sum()/norm))
        record["sha256"]=hashlib.sha256(y.cpu().view(torch.uint8).numpy()).hexdigest()
        unstable=None
        for t in range(a.checks):
            if t%3==0:
                out.fill_(float("nan"))
                ws.state.fill_(float("nan"))
            if t%2:
                g.replay()
            else:
                run()
            if not torch.equal(y,out):
                unstable=(t,int((y!=out).sum()))
                break
        if unstable:
            assert name.startswith("diag")
            records[name]=dict(record,rejected="unstable",first_bad=unstable)
            print("REJECT unstable",name,layer,ctx,unstable,flush=True)
            continue
        if a.save and name in ("diagren","diagrenscalar") and ctx==32768:
            dest=a.save/f"L{layer}"
            dest.mkdir(exist_ok=True,parents=True)
            torch.save(y.cpu(),dest/(folder.name+".pt"))
        records[name]=record
        ops[name]=run
        ops[name+".main"]=lambda v=ws,y=out:v.launch(0,y)
    times=time_graphs(ops,a.repeats,5)
    print(layer,ctx,{k:(round(times["median_ms"][k],4),round(v["algo_l2"]*100,4),v["resources"][:2]) for k,v in records.items() if k in ops},flush=True)
    return dict(layer=layer,context=ctx,arms=records,**times)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("history",type=Path)
    p.add_argument("guard",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--flags",nargs="+",default=["diagren","diagrenhalf","diagrenscalar"])
    p.add_argument("--layers",type=int,nargs="+",required=True)
    p.add_argument("--contexts",type=int,nargs="+",default=[16384,24576,32768])
    p.add_argument("--checks",type=int,default=32)
    p.add_argument("--repeats",type=int,default=41)
    p.add_argument("--save",type=Path)
    args=p.parse_args()
    payload=dict(gpu=os.environ["PV_GPU"],fixed_calibration=True,checks=args.checks,
                 cases=[measure(args,l,c) for l in args.layers for c in args.contexts])
    with args.out.open("x") as f:
        json.dump(payload,f,indent=2,allow_nan=False)
