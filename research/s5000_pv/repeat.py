"""Check every repeated output, identifying which intermediate differs on the first mismatch."""
from pathlib import Path
import argparse
import os
import json
import hashlib
import torch

from graph import read,capture_graph
from runtime import Workspace
from trial import check_build,diff


def run(a,name,data):
    d=a.build/name
    sig=check_build(d)
    v=Workspace(data,d/"candidate.so",a.tail/"candidate.so",name)
    y=torch.empty_like(data[0].codes,dtype=torch.bfloat16)
    v.state.zero_()
    v.value.zero_()
    v.hist.zero_()
    v.run(y)
    assert torch.isfinite(y).all()
    expected=y.clone()
    state=v.state.clone()
    stage=[z.clone() for z in (v.key,v.hist,v.value,v.scales)]
    def both():
        v.launch(0,y)
        v.launch(1,y)
        return y
    g,_=capture_graph(torch.musa,both if not a.stage else lambda:v.run(y))
    h=hashlib.sha256(expected.cpu().view(torch.uint8).numpy()).hexdigest()
    result=dict(name=name,history_sha256=sig["candidate.so"],expected=h,total=0,differences=[])
    for i in range(a.repeats):
        if not i%16:
            # Reuse the same allocation while testing all writes.
            y.fill_(float("nan"))
            v.state.fill_(0.)
        if i%2:
            g.replay()
        elif a.stage:
            v.run(y)
        else:
            both()
        result["total"]+=1
        if not torch.equal(y,expected):
            err=dict(iteration=i,graph=bool(i%2),elements=int((y!=expected).sum()),
                     l2=diff(y,expected) if torch.isfinite(y).all() else None,
                     state_diff=int((v.state!=state).sum()),
                     changed_inputs=[key for key,u,w in zip(("K","V8","V16","scales"),stage,
                                    (v.key,v.hist,v.value,v.scales)) if not torch.equal(u,w)])
            result["differences"].append(err)
            print(name,err,flush=True)
            if len(result["differences"])>=a.stop:
                break
    print(name,result["total"],"mismatches",len(result["differences"]),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("build",type=Path)
    p.add_argument("tail",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("names",nargs="+")
    p.add_argument("--layer",type=int,default=23)
    p.add_argument("--ctx",type=int,default=24576)
    p.add_argument("--repeats",type=int,default=1024)
    p.add_argument("--stage",action="store_true")
    p.add_argument("--stop",type=int,default=3)
    args=p.parse_args()
    data=read(args.ctx,args.layer)
    proof=check_build(args.tail)
    rows=dict(gpu=os.environ["PV_GPU"],layer=args.layer,context=args.ctx,
              tail=proof["candidate.so"],with_stage=args.stage,repeats=args.repeats,variants=[])
    for name in args.names:
        rows["variants"].append(run(args,name,data))
        args.output.write_text(json.dumps(rows,indent=2,allow_nan=False))
