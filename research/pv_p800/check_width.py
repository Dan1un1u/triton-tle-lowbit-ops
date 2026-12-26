"""Measure how many repeated row subgroups fit in the time of a 64-row PV.

Only the first h distinct rows are checked at size h. Timed commands alternate
between two output slots and repeat that same prefix. The inputs are real,
the layout is 64x640, and absolute RNE operands match the earlier tile probe.
No evidence here alone establishes an achievable full-kernel speedup.
"""
import hashlib
import json
import os
from pathlib import Path
from statistics import median

import torch
import vllm_xpu._C  # noqa
from launch_sdnn import SdnnKernel
from probe_tile import panels,err,C,D,N,ROWS


def one(layer,op,out):
    host,_=panels(layer)
    _,_,p,u,v,vi=host
    ref=[p.float().transpose(1,2)@v.float(),u.float().transpose(1,2)@vi.float()]
    inputs=[x.cuda() for x in (p,u,v,vi)]
    output=torch.empty((N,2,2,C,32),dtype=torch.float32,device="cuda")
    cycles=torch.empty(N,dtype=torch.int64,device="cuda")
    count=32
    heights=(64,32,16,8,4,2,1)
    sequence=[(h,a) for h in heights for a in (0,1,2)]
    def run(h,arm):
        output.fill_(float("nan"))
        cycles.fill_(-1)
        op(*inputs,output,cycles,h,arm,count,clusters=N,cores=8)
        clocks=cycles.cpu().tolist()
        assert min(clocks)>0
        return clocks
    def check(h,arm):
        actual=output.cpu().transpose(-1,-2).reshape(N,2,ROWS,C)
        base=ref[int(arm>0)][:,:h,:D+1]
        per=[]
        for j in range(2):
            current=actual[:,j,:h,:D+1]
            expected=base*(1. if arm==0 else .25 if arm==2 and j==1 else .5)
            if not torch.isfinite(current).all():
                return None
            per.append(err(current,expected))
        return per
    for h,a in sequence:
        run(h,a)
        results=check(h,a)
        legal=results and all(t["l2"]<=1.e-4 for t in results)
        out[f"{h}_{a}"]=dict(arm=a,rows=h,groups=64//h,check=results,ok=bool(legal),medians=[])
        print("WIDTH",layer,h,a,str(bool(legal)),flush=True)
    for scan in range(9):
        order=sequence[scan*5%21:]+sequence[:scan*5%21]
        for h,a in order:
            entry=out[f"{h}_{a}"]
            if not entry["ok"]:
                continue
            values=run(h,a)
            assert check(h,a)==entry["check"]
            entry["medians"].append(median(values)/count)
    for key,entry in out.items():
        if entry["ok"]:
            entry["cycles"]=median(entry["medians"])
            print("WIDTH_CLOCK",layer,key,entry["cycles"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    op=SdnnKernel("pv_width","pv_width.xpubin")
    summary=dict(binary=hashlib.sha256(op.blob).hexdigest(),samples=9,iterations=32,
      board=hashlib.sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],results={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in [144,191]:
            one(layer,op,summary["results"].setdefault(layer,{}))
            Path("matrix-width.json").write_text(json.dumps(summary,allow_nan=False))
