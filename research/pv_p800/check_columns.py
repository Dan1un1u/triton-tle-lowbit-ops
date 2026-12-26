"""Measure complementary INT8 and FP16 PV commands on prepacked real operands.

Every protected key consumes the original EW weight and FP16 V. The INT8
command only sees the remaining columns. No charge for sorting, selection
or layout. The measured references include the final mass column.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

import torch
from check_exceptions import SdnnKernel, N, ROWS, C, K, err
from shared_selection import panel_rows

WIDTHS=tuple(range(0,K,64))


def extract(idx):
    frame=torch.load(f"/states/tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
    banks,v,qv,vg=panel_rows(frame,idx,idx%4,0,operands=True)
    mass=torch.stack([(x[:,keep]/d[keep]).sum(1)for x,keep,d,_ in banks]).sum(0)
    order=mass.argsort(dim=1,descending=True,stable=True)
    rows=[]
    for j,(x,_,_,_) in enumerate(banks[:N]):
        t=(j*7+idx)%24
        select=order[t]
        f=torch.zeros(K,C,dtype=torch.half)
        f[:,:128]=v[t,select]
        f[:,128]=1.
        q=torch.zeros(K,C,dtype=torch.int8)
        q[:,:128]=qv[t,select]
        q[:,128]=vg
        rows.append((x[t].T[select].half(),f,q.flip(0)))
    p,val,int_v=(torch.stack(z).contiguous() for z in zip(*rows))
    assert p.shape==(N,K,ROWS) and torch.isfinite(p).all()
    op={}
    ref={}
    full=p.transpose(1,2).float()@val.float()
    for w in WIDTHS:
        peak=p[:,w:].float().amax((1,2))
        gain=127./peak.clamp_min(1.e-7)
        pq=(p.flip(1).float()*gain[:,None,None]).round_().clamp_(0.,127.).to(torch.int8)
        raw=torch.stack([torch._int_mm(a[:K-w].T,b[:K-w])for a,b in zip(pq,int_v)])
        scale=(gain*vg).reciprocal()
        assert raw.dtype==torch.int32
        hard=p[:,:w].transpose(1,2).float()@val[:,:w].float()
        low=raw.float()*scale[:,None,None]
        assert torch.isfinite(low).all() and torch.isfinite(hard).all()
        ref[w]=(full,low,low+hard,low+hard)
        op[w]=(pq.cuda(),scale.cuda())
    operands=p.cuda(),val.cuda(),int_v.cuda()
    return operands,op,ref


def measure(idx,op):
    (p,v,c),buf,ref=extract(idx)
    output=torch.empty((N,16,2,C,32),dtype=torch.float32,device="cuda")
    clocks=torch.empty(N,dtype=torch.long,device="cuda")
    plans=[]
    for b in (1,2,4,8):
        plans.append((b,0,0))
        for w in WIDTHS:
            plans.append((b,1,w))
            if w:
                plans.extend([(b,2,w),(b,3,w)])
    records={k:dict(batch=k[0],arm=k[1],columns=k[2],cycles=[],max_l2=0.)for k in plans}
    for turn in range(-1,9):
        start=(turn*29)%len(plans)
        for b,a,w in plans[start:]+plans[:start]:
            output.fill_(float("nan"))
            clocks.fill_(-1)
            q,g=buf[w]
            op(p,v,q,c,output,clocks,g,w,a,64,b,clusters=N,cores=8)
            values=clocks.cpu().tolist()
            assert min(values)>0
            y=output[:,:2*b].cpu().transpose(-1,-2).reshape(N,2*b,ROWS,C)[:,:,:,:129]
            expected=ref[w][a][:,:,:129]
            assert torch.isfinite(y).all() and torch.equal(y,y[:,:1].expand_as(y))
            l2=err(y[:,0],expected)["l2"]
            assert l2<1.e-4,(idx,b,a,w,l2)
            r=records[b,a,w]
            r["max_l2"]=max(l2,r["max_l2"])
            if turn>=0:
                r["cycles"].append(median(values)/64)
        print("ROTATION",idx,turn,flush=True)
    for r in records.values():
        r["median"]=median(r["cycles"])
        if r["batch"]==2 and r["arm"]!=2:
            print("COLUMN_COST",idx,r["arm"],r["columns"],r["median"],flush=True)
    return dict(records=list(records.values()))


if __name__=="__main__":
    torch.set_num_threads(3)
    k=SdnnKernel("pv_split_columns","pv_split_columns.xpubin")
    trace=dict(sha256=sha256(k.blob).hexdigest(),panels=N,repeats=64,
             board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             sources={},results={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in (144,191):
            trace["sources"][idx]=sha256(Path(f"/states/tail-layer-{idx}.pt").read_bytes()).hexdigest()
            trace["results"][idx]=measure(idx,k)
            Path("column-clocks.json").write_text(json.dumps(trace,allow_nan=False))
