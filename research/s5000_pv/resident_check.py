"""Prove incremental K/V staging produces the exact ordinary verified history inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from graph import read, digest, time_graphs
from runtime import Workspace
from resident import Residency
from seal import paths,verify


def check(h,case,layer,repeats):
    data=read(32768,layer)
    q,k,v,pt,seq,offset,ctx,scale=data
    out=torch.empty_like(q.codes,dtype=torch.bfloat16)
    full=torch.empty_like(out)
    results={}
    normal={}
    inc={}
    for ctx in (16384,24576,32768):
        # Three causally nested physical page prefixes of the exact same
        # 32K snapshot. Hold Q fixed for the mechanical equivalence test.
        snap=(q,k,v,pt,torch.full_like(seq,ctx),offset,ctx,scale)
        plain=normal[ctx]=Workspace(snap,h/"candidate.so",paths(h)[1]/"candidate.so",
                                    case["variant"],case["block"],case["cols"])
        if ctx==16384:
            pool=Residency(plain)
        plain.run(full)
        z=inc[ctx]=pool.run(snap,out,layer)
        n,p=z.pages,z.prefix
        assert torch.equal(full,out) and torch.isfinite(out).all(),(layer,ctx)
        assert torch.equal(z.key[:n],plain.key)
        assert torch.equal(z.hist[p:n],plain.hist[p:])
        assert torch.equal(z.scales[:n*256+1024],plain.scales)
        assert torch.equal(z.value[:p],plain.value[:p])
        assert torch.equal(z.value[n-128:n],plain.value[n-128:n])
        results[ctx]=hashlib.sha256(out.cpu().view(torch.uint8).numpy()).hexdigest()
        if ctx<32768:
            # Stand in for intervening layers overwriting the common buffer.
            z.value.fill_(float("nan"))
            z.state.fill_(float("nan"))
    def standard():
        for ctx,ws in normal.items():
            ws.run(full,None if ctx==16384 else normal[16384].meta)
        return full
    def append():
        for ctx,ws in inc.items():
            pool.stage(ws)
            ws.launch(0,out)
            ws.launch(1,out)
        return out
    def stages():
        for ws in inc.values():
            pool.stage(ws)
    def whole():
        for ctx,ws in normal.items():
            if ctx==16384:
                ws.calibrate()
            else:
                ws.meta.copy_(normal[16384].meta)
            ws.stage()
    times=time_graphs(dict(regular=standard,incremental=append,prep_all=whole,prep_incremental=stages),repeats)
    assert torch.equal(out,full)
    print("layer",layer,times["median_ms"],flush=True)
    return dict(outputs=results,bytes_per_layer=pool.allocated_bytes(),**times)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("history",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--repeats",type=int,default=19)
    a=p.parse_args()
    case=verify(a.history)
    rows={i:check(a.history,case,i,a.repeats) for i in (47,0,23)}
    assert rows[47]["outputs"][32768]==case["output_sha256"]
    result=dict(gpu=os.environ["PV_GPU"],case=case,resident=digest(Path(__file__).with_name("resident.py")),layers=rows)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
