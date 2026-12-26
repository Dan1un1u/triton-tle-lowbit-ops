"""Isolate the unquantized guard tail. One fixed state, one variable at a time."""
from pathlib import Path
import os
import argparse
import json
import torch
from graph import read,capture_graph,time_graphs
from float_path import FloatWorkspace
from trial import check_build,diff


def run(args,layer,ctx):
    x=read(ctx,layer)
    hist=check_build(args.history)
    y=torch.empty_like(x[0].codes,dtype=torch.bfloat16)
    report=dict(layer=layer,context=ctx,history=hist["candidate.so"],tails={})
    ops={}
    z=None
    for name in args.tails:
        path=args.history.parent/name
        key=check_build(path)["candidate.so"]
        w=FloatWorkspace(x,args.history/"candidate.so",path/"candidate.so")
        if z is None:
            z=w
            w.state.zero_()
            w.run(y)
            ref=y.clone()
            assert torch.isfinite(ref).all()
            states=w.state.clone()
        else:
            for f in ("key","value","scales","state","linear"):
                setattr(w,f,getattr(z,f))
        def call(ws=w):
            ws.launch(1,y)
            return y
        call()
        assert torch.equal(y,ref),(name,diff(y,ref))
        ops[name]=call
        g,_=capture_graph(torch.musa,call)
        r=report["tails"][name]=dict(sha=key,failures=[])
        for i in range(args.count):
            if i%16==0:
                y.zero_()
            if i%2:
                g.replay()
            else:
                call()
            if not torch.equal(y,ref):
                ix=(y!=ref).nonzero().cpu()
                item=dict(iteration=i,graph=bool(i%2),elements=len(ix),l2=diff(y,ref),
                          q_range=[int(ix[:,0].min()),int(ix[:,0].max())],heads=ix[:,1].unique().tolist(),
                          lanes=ix[:,2].unique().tolist()[:16])
                r["failures"].append(item)
                print(layer,ctx,name,item,flush=True)
                if len(r["failures"])>=args.stop:
                    break
        r["checked"]=i+1
        assert torch.equal(states,w.state)
        print(layer,ctx,name,i+1,len(r["failures"]),flush=True)
    report.update(**time_graphs(ops,31))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("history",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("tails",nargs="+")
    p.add_argument("--cases",default="23x8192,23x24576,47x32768,0x32768")
    p.add_argument("--count",type=int,default=4096)
    p.add_argument("--stop",type=int,default=3)
    a=p.parse_args()
    data=dict(gpu=os.environ["PV_GPU"],count=a.count,cases=[])
    for case in a.cases.split(","):
        data["cases"].append(run(a,*map(int,case.split("x"))))
        a.output.write_text(json.dumps(data,indent=2,allow_nan=False))
