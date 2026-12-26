"""Check the archived causal path by itself. No repacking/rebuilding within the loop."""
import argparse
from pathlib import Path
import json
import os
import torch
from graph import Split,read,parts,HISTORY,capture_graph

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--count",type=int,default=6144)
    p.add_argument("--layer",type=int,default=23)
    p.add_argument("--ctx",type=int,default=24576)
    a=p.parse_args()
    split=Split(read(a.ctx,a.layer))
    split.stage()
    (h,t),_,meta=parts(HISTORY)
    split.call(h)
    split.call(t)
    origin=split.out.clone()
    state=split.state.clone()
    assert torch.isfinite(origin).all()
    def call():
        split.call(t)
        return split.out
    g,_=capture_graph(torch.musa,call)
    errs=[]
    for i in range(a.count):
        if i%16==0:
            split.out.fill_(0.)
        if i%2:
            g.replay()
        else:
            call()
        if not torch.equal(origin,split.out):
            x=(origin!=split.out).nonzero().cpu()
            item=dict(i=i,elements=len(x),q_range=[int(x[:,0].min()),int(x[:,0].max())],
                      heads=x[:,1].unique().tolist(),relative_l2=float(
                          (origin.float()-split.out.float()).norm()/origin.float().norm()))
            print(item,flush=True)
            errs.append(item)
            if len(errs)>=6:
                break
    assert torch.equal(state,split.state)
    print(i+1,len(errs))
    a.output.write_text(json.dumps(dict(gpu=os.environ["PV_GPU"],layer=a.layer,
                       context=a.ctx,hashes=meta["sha256"],count=i+1,errors=errs),indent=2))
