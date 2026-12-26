"""Factor the gain into Softmax/publication and PV format, holding physical KV fixed."""
from pathlib import Path
import argparse
import os
import json
import torch
from graph import HISTORY, Split, parts, read, time_graphs, digest
from trial import check_build, diff
from runtime import Workspace


def one(a,layer,ctx):
    x=Split(read(ctx,layer))
    x.stage()
    (frozen,tail),_,_=parts(HISTORY)
    def run(fn):
        x.stage()
        x.call(fn)
        x.call(tail)
        return x.out
    reference=run(frozen).clone()
    ops={"frozen":lambda:run(frozen),"frozen.history":lambda:x.call(frozen)}
    stats={}
    keep=[]
    for path in a.fp:
        name=path.name
        info=check_build(path)
        (fn,_),_,meta=parts(path/"candidate.so")
        ops[name]=lambda fn=fn:run(fn)
        ops[name+".history"]=lambda fn=fn:x.call(fn)
        stats[name]=dict(hash=info["candidate.so"],resources=meta["resources"])
    for path in a.quant:
        name=path.name
        info=check_build(path)
        z=torch.empty_like(reference)
        w=Workspace(x.fixture,path/"candidate.so",a.tail/"candidate.so",name)
        keep.append((z,w))
        ops[name]=lambda w=w,z=z:w.run(z)
        ops[name+".history"]=lambda w=w,z=z:w.launch(0,z)
        stats[name]=dict(hash=info["candidate.so"],tail=check_build(a.tail)["candidate.so"])
    for key,s in stats.items():
        z=ops[key]().clone()
        assert torch.isfinite(z).all()
        for _ in range(a.stress):
            assert torch.equal(ops[key](),z),key
        s["vs_frozen"]=diff(z,reference)
        print(ctx,layer,key,s["vs_frozen"],flush=True)
    times=time_graphs(ops,a.repeats)
    print(ctx,layer,times["median_ms"],flush=True)
    return dict(ctx=ctx,layer=layer,stats=stats,**times)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("tail",type=Path)
    p.add_argument("--fp",type=Path,nargs="+",required=True)
    p.add_argument("--quant",type=Path,nargs="+",required=True)
    p.add_argument("--stress",type=int,default=10)
    p.add_argument("--repeats",type=int,default=25)
    p.add_argument("--cases",default="47x32768,23x16384,23x24576,23x32768,0x32768")
    a=p.parse_args()
    results=dict(gpu=os.environ["PV_GPU"],frozen=digest(HISTORY),cases=[])
    for case in a.cases.split(","):
        results["cases"].append(one(a,*map(int,case.split("x"))))
        a.output.write_text(json.dumps(results,indent=2,allow_nan=False))
