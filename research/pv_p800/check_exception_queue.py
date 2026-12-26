"""Separate an extra matrix command from its dependency fence.

INT8 and FP16 consume the exact prepacked panels of check_exceptions.py.
A result is accepted only after both sets of all batch outputs, including
column 129, are finite and checked for every rotation.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

import torch

from check_exceptions import inputs, err, SdnnKernel, N, ROWS, C, WIDTHS


def run(idx,kernel):
    p,extra,codes,v=inputs(idx)
    full=p.transpose(1,2).float()@v.float()
    raw=torch.stack([torch._int_mm(s.T,q) for s,q in zip(codes,v)])
    assert raw.dtype==torch.int32
    low=raw.float()*(1./127.)
    refs={w:low+extra[:,:w].transpose(1,2).float()@v[:,:w].float() for w in WIDTHS}
    refs[0]=low
    fp,res,both,c,v8=[t.contiguous().cuda() for t in (p,extra,v.half(),codes,v)]
    output=torch.empty((N,16,2,C,32),dtype=torch.float32,device="cuda")
    clocks=torch.empty((N,),dtype=torch.int64,device="cuda")
    plans=[]
    for b in (1,2,4,8):
        plans.extend([(b,0,640),(b,1,0)])
        plans.extend((b,arm,w) for w in WIDTHS for arm in (2,3))
    result={t:dict(batch=t[0],arm=t[1],columns=t[2],cycles=[],max_l2=0.) for t in plans}
    for turn in range(-1,9):
        start=(turn*23)%len(plans)
        for b,a,w in plans[start:]+plans[:start]:
            clocks.fill_(-1)
            output.fill_(float("nan"))
            kernel(fp if not a else res,both,c,v8,output,clocks,w,a,64,b,clusters=N,cores=8)
            values=clocks.cpu().tolist()
            assert min(values)>0
            actual=output[:,:2*b].cpu().transpose(-1,-2).reshape(N,2*b,ROWS,C)
            ref=full if a==0 else refs[w]
            data=actual[:,:,:,:129]
            assert torch.isfinite(data).all()
            assert torch.equal(data,data[:,:1].expand_as(data))
            score=err(data[:,0],ref[:,:,:129])["l2"]
            assert score<1.e-4,(idx,b,a,w,score)
            record=result[b,a,w]
            record["max_l2"]=max(score,record["max_l2"])
            if turn>=0:
                record["cycles"].append(median(values)/64)
        print("ROTATION",idx,turn,flush=True)
    for key,r in result.items():
        r["median"]=median(r["cycles"])
        if key[2] in (640,0,32,128,256):
            print("BURST",idx,*key,r["median"],flush=True)
    return dict(records=list(result.values()))


if __name__=="__main__":
    torch.set_num_threads(3)
    k=SdnnKernel("pv_exception_queue","pv_exception_queue.xpubin")
    trace=dict(sha256=sha256(k.blob).hexdigest(),panels=N,repeats=64,
             board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             sources={},results={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in (144,191):
            trace["sources"][idx]=sha256(Path(f"/states/tail-layer-{idx}.pt").read_bytes()).hexdigest()
            trace["results"][idx]=run(idx,k)
            Path("exception-queue.json").write_text(json.dumps(trace,allow_nan=False))
