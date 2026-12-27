"""Estimate marginal cost of SQMMA on the same interleaved history layout.

Only the x1 arms are numerically meaningful. All other variants are deliberately
unsealable. x0 keeps the last PV. x2/x3 repeat the operation inside the same
TCE group and leave the number of K/V transactions unchanged. Marginal cost
is a sensitivity, never a disjoint share of kernel duration or a peak rate.
"""
import argparse
import json
import os
from pathlib import Path

import torch
from graph import read,time_graphs
from probe31 import describe,verified
from trial import check_build
from float_path import FloatWorkspace
from runtime import Workspace

FLAGS={"1":"","0":"diagnopv","2":"diagtwov","3":"diagthreev","q2":"diagtwoq"}


def run(layer,context,paths,reps):
    data=read(context,layer)
    ops={}
    lib={}
    out=torch.empty_like(data[0].codes,dtype=torch.bfloat16)
    assert len(paths) in (2,3)
    for number,p in enumerate(paths):
        group=("fp16" if p.name.startswith("fp-") else "triple" if number==2 else "fp8")
        if group=="triple":
            assert p.name.replace("-k3-v3-","-")==paths[0].name
        ctl=verified(data,p)
        ctl.run(out)
        torch.musa.synchronize()
        assert torch.isfinite(out).all()
        for lab,flag in FLAGS.items():
            name=group+"."+lab
            work=ctl
            if flag:
                d=p.with_name(p.name+"-"+flag if group=="fp16" else
                              p.name.replace("-epi-","-"+flag+"-epi-"))
                check_build(d)
                args=(data,d/"candidate.so",Path(ctl.parts[1][0]._name))
                if group=="fp16":
                    work=FloatWorkspace(*args)
                else:
                    work=Workspace(*args,d.name,ctl.block,ctl.cols)
                # Eliminate stage variability between runs; measured region starts
                # after gather, still includes TME fetches and the history write.
                for key in ("key","hist","value","scales","linear"):
                    setattr(work,key,getattr(ctl,key))
            ops[name]=lambda w=work:w.launch(0,out)
            lib[name]=describe(work)
            assert lib[name]["occupancy"]==2 and lib[name]["resources"][1]==0
    ts=time_graphs(ops,reps,5)
    print(context,layer,{k:round(x,4) for k,x in ts["median_ms"].items()},flush=True)
    return dict(context=context,layer=layer,libs=lib,**ts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fp8",type=Path)
    p.add_argument("fp16",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--triple",type=Path,help="Include FP8 triple-buffer sibling in the same replay")
    p.add_argument("--case",action="append",required=True)
    p.add_argument("--reps",type=int,default=71)
    a=p.parse_args()
    obj=dict(card=os.environ["PV_GPU"],diagnostic=True,labels=FLAGS,cases=[])
    for case in a.case:
        layer,context=map(int,case.split("x"))
        paths=(a.fp8,a.fp16,a.triple) if a.triple else (a.fp8,a.fp16)
        obj["cases"].append(run(layer,context,paths,a.reps))
    a.dest.write_bytes((json.dumps(obj,allow_nan=False)+"\n").encode())
