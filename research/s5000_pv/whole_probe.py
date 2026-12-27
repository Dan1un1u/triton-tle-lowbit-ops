"""One-kernel screen. Not a correctness or deployment certificate."""
from pathlib import Path
import argparse
import json
import os
import torch

from graph import read,capture_graph,time_graphs,native
from probe31 import describe,verified
from runtime import Workspace
from trial import check_build,diff


def screen(args,l,c):
    data=read(c,l)
    q,k,v,pt,seq,off,ctx,scale=data
    reference=torch.empty_like(q.codes,dtype=torch.bfloat16)
    assert native.prefill_paged_attention(q,k,v,pt,seq,off,reference,c,scale)
    control=verified(data,args.history)
    current=control.run(torch.empty_like(reference)).clone()
    assert torch.isfinite(current).all()
    report={}
    ops={}
    for folder in [args.history,*[args.history.parent/z for z in args.more]]:
        fused=folder!=args.history
        if fused:
            check_build(folder)
            ws=Workspace(data,folder/"candidate.so",control.parts[1][0]._name,folder.name)
            assert ws.prefix==ws.suffix==0 and "whole" in folder.name
            # Other diagnostic shapes failed or returned non-reproducible
            # output. Only the completed five-squad control may run here.
            flags=folder.name.split("-")
            if "wholelean" not in flags or any(x.startswith('s') and x[1:].isdigit() for x in flags):
                raise ValueError("uncertified one-kernel screen")
        else:
            ws=control
        out=torch.empty_like(current)

        def op(w=ws,x=out,full=fused):
            w.calibrate()
            w.stage()
            w.launch(0,x)
            if not full:
                w.launch(1,x)
            return x
        def body(w=ws,x=out,full=fused):
            w.launch(0,x)
            if not full:
                w.launch(1,x)
            return x
        rec=describe(ws)
        report[folder.name]=rec
        print("launch",folder.name,rec["resources"],flush=True)
        # Exclude register spills before launching any diagnostic copy.
        if fused and rec["resources"][1]:
            rec["skipped"]="local memory"
            continue
        if "wholeraw" in folder.name:
            op()
            ops[folder.name+".body"]=body
            continue
        expected=op().clone()
        if not torch.isfinite(expected).all():
            rec["finite"]=False
            continue
        rec.update(finite=True,algo_l2=diff(expected,reference),vs_current=diff(expected,current),unstable=[])
        graph,_=capture_graph(torch.musa,op)
        for i in range(args.checks):
            if i%4==0:
                out.fill_(float("nan"))
                ws.state.fill_(float("nan"))
            if i%2:
                op()
            else:
                graph.replay()
            if not torch.equal(out,expected):
                rec["unstable"].append([i,int((out!=expected).sum())])
        if not rec["unstable"]:
            ops[folder.name]=op
            ops[folder.name+".body"]=body
    timing=time_graphs(ops,args.repeats,5)
    for h,val in report.items():
        print(l,c,h.split("postexp-")[-1],val.get("occupancy"),val.get("algo_l2"),len(val.get("unstable",[])),
              timing["median_ms"].get(h),timing["median_ms"].get(h+".body"),flush=True)
    return dict(layer=l,context=c,rows=report,**timing)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("history",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("more",nargs="+")
    p.add_argument("--case",action="append")
    p.add_argument("--repeats",type=int,default=37)
    p.add_argument("--checks",type=int,default=20)
    a=p.parse_args()
    d=dict(gpu=os.environ["PV_GPU"],base=a.history.name,checks=a.checks,diagnostic=True,cases=[])
    for item in a.case or ["47x32768","26x32768","23x32768"]:
        d["cases"].append(screen(a,*map(int,item.split("x"))))
        a.output.write_text(json.dumps(d,allow_nan=False))
