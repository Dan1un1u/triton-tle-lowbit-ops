"""Isolate FP16 guard consumption by replaying one frozen state in each causal kernel."""
from pathlib import Path
import argparse
import json
import os
import torch
from graph import read,capture_graph,time_graphs
from runtime import Workspace
from trial import check_build,diff


def run(args):
    case=read(args.ctx,args.layer)
    hist=check_build(args.history)
    y=torch.empty_like(case[0].codes,dtype=torch.bfloat16)
    probe={}
    times={}
    report=dict(gpu=os.environ["PV_GPU"],layer=args.layer,context=args.ctx,count=args.count,
                history=hist["candidate.so"],tails=probe)
    for name in args.tails:
        path=args.history.parent/name
        key=check_build(path)["candidate.so"]
        z=Workspace(case,args.history/"candidate.so",path/"candidate.so",args.history.name)
        if not probe:
            z.run(y)
            base=z
            ref=y.clone()
            assert torch.isfinite(ref).all()
            states=z.state.clone()
        else:
            for f in ("key","value","scales","state","linear"):
                setattr(z,f,getattr(base,f))
        def call(ws=z):
            ws.launch(1,y)
            return y
        call()
        err=diff(y,ref)
        assert torch.equal(y,ref) or args.allow_roundoff and float(err)<.01,(name,err)
        target=y.clone()
        times[name]=call
        g,_=capture_graph(torch.musa,call)
        record=probe[name]=dict(sha=key,failures=[],vs_base=err)
        for i in range(args.count):
            if i%16==0:
                y.zero_()
            if i%2:
                g.replay()
            else:
                call()
            if not torch.equal(y,target):
                ix=(y!=target).nonzero().cpu()
                item=dict(iteration=i,graph=bool(i%2),elements=len(ix),l2=diff(y,target),
                          q_range=[int(ix[:,0].min()),int(ix[:,0].max())],heads=ix[:,1].unique().tolist(),
                          lanes=ix[:,2].unique().tolist()[:16])
                record["failures"].append(item)
                print(name,item,flush=True)
                if len(record["failures"])>=args.stop:
                    break
        record["checked"]=i+1
        assert torch.equal(states,z.state)
        if record["failures"]:
            del times[name]
        print(name,i+1,len(record["failures"]),err,flush=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    result=time_graphs(times,args.repeats)
    report.update(**result)
    print(result["median_ms"],flush=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("history",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("tails",nargs="+")
    p.add_argument("--layer",type=int,default=23)
    p.add_argument("--ctx",type=int,default=24576)
    p.add_argument("--count",type=int,default=4096)
    p.add_argument("--stop",type=int,default=4)
    p.add_argument("--repeats",type=int,default=41)
    p.add_argument("--allow-roundoff",action="store_true")
    run(p.parse_args())
