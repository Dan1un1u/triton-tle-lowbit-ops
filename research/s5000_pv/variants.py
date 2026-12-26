"""Check the same numerical recipe on different schedules before collecting useful timings."""
import os
import json
from pathlib import Path
import argparse
import torch
from graph import capture_graph, read, digest, time_graphs, parts
from runtime import Workspace
from trial import check_build, diff


def main():
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("directory",type=Path)
    p.add_argument("tail",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("names",nargs="+")
    p.add_argument("--layer",type=int,default=47)
    p.add_argument("--context",type=int,default=32768)
    p.add_argument("--checks",type=int,default=32)
    p.add_argument("--repeats",type=int,default=21)
    p.add_argument("--hm-tail",type=Path,help="Required for the aligned head-major layout")
    p.add_argument("--parts",action="store_true",help="Also benchmark isolated staging and history")
    a=p.parse_args()
    data=read(a.context,a.layer)
    rows={}
    ops={}
    tail=check_build(a.tail)
    for folder in [a.base]+[a.directory/x for x in a.names]:
        name=folder.name
        assert name not in rows
        recipe=check_build(folder)
        assert "clock" not in name and "e4" in name
        suffix=a.hm_tail if "hm" in name.split("-") else a.tail
        assert suffix is not None and (("hm" in name.split("-"))==(suffix.name=="epi28-g1x0"))
        tb=check_build(suffix)
        m=Workspace(data,folder/"candidate.so",suffix/"candidate.so",name)
        z=torch.empty_like(data[0].codes,dtype=torch.bfloat16)
        def step(w=m,y=z):
            return w.run(y)
        step()
        torch.musa.synchronize()
        if not rows:
            ref=z.clone()
            assert torch.isfinite(ref).all()
        g,_=capture_graph(torch.musa,step)
        counts=[]
        errs=[]
        for i in range(a.checks):
            if i%4==0:
                m.state.fill_(i)
                z.fill_(float("nan"))
            if i%2:
                step()
            else:
                g.replay()
            if not torch.equal(z,ref):
                counts.append(int((z!=ref).sum()))
                errs.append(diff(z,ref) if torch.isfinite(z).all() else None)
        _,_,info=parts(folder/"candidate.so")
        rows[name] = dict(sha=recipe["candidate.so"],paired_tail=tb["candidate.so"],mismatch=counts,rel_l2=errs,
                          resources=info["resources"],occupancy=info["occupancy"])
        print(name,info["resources"][0],info["occupancy"],"differed",len(counts),"max",max(counts,default=0),flush=True)
        if not counts:
            ops[name] = step
            if a.parts:
                ops[name+".stage"]=m.stage
                ops[name+".history"]=lambda w=m,t=z:w.launch(0,t)
                ops[name+".tail"]=lambda w=m,t=z:w.launch(1,t)
    assert a.base.name in ops
    times=time_graphs(ops,a.repeats)
    print(times["median_ms"])
    a.output.write_text(json.dumps(dict(gpu=os.environ["PV_GPU"],layer=a.layer,context=a.context,
                checks=a.checks,tail=tail["candidate.so"],rows=rows,**times),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
