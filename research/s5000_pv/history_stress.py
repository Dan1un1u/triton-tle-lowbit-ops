"""Check every word of the FP32 boundary before the tail sees it."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import torch
from graph import read, capture_graph
from runtime import Workspace
from trial import check_build


def run(a):
    p=a.history
    alt=p.parent / p.name.replace("-vendor-","-")
    sig=[check_build(item)["candidate.so"] for item in (p,alt)]
    rows=[]
    report=dict(gpu=os.environ["PV_GPU"],hashes=sig,history=p.name,rows=rows)
    for case in a.cases.split(","):
        l,c=map(int,case.split("x"))
        data=read(c,l)
        z=torch.empty_like(data[0].codes,dtype=torch.bfloat16)
        ctrl=Workspace(data,alt/"candidate.so",a.tail/"candidate.so",alt.name)
        ctrl.state.zero_()
        ctrl.run(z)
        assert torch.isfinite(z).all() and torch.isfinite(ctrl.state).all()
        rec=dict(layer=l,ctx=c,errors=[],reference=hashlib.sha256(
            ctrl.state.cpu().view(torch.uint8).numpy()).hexdigest())
        rows.append(rec)
        w=Workspace(data,p/"candidate.so",a.tail/"candidate.so",p.name)
        w.state.zero_()
        w.calibrate()
        w.stage()
        def op():
            w.launch(0,z)
            return w.state
        g,_=capture_graph(torch.musa,op)
        for i in range(a.count):
            if i%16==0:
                w.state.fill_(float("nan"))
            if i%2:
                g.replay()
            else:
                op()
            if not torch.equal(ctrl.state,w.state):
                ix=(ctrl.state!=w.state).nonzero()
                rec["errors"].append(dict(iteration=i,elements=len(ix),group=ix[0,:2].tolist()))
                if len(rec["errors"])>=3:
                    break
        rec["checked"]=i+1
        print(case,rec["checked"],rec["errors"],flush=True)
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("history",type=Path)
    p.add_argument("tail",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--count",type=int,default=1536)
    p.add_argument("--cases",default="23x24576,23x16384,47x32768")
    run(p.parse_args())
