"""Recover P precision at no extra matrix cost? Test small controlled saturation.

Keep the actual contiguous spans, the same repairs and whole 64x640 P banks.
Use CPU signed int8 products for all logits and code contractions. Per-bank
selection after seeing the true output is deliberately an optimistic oracle.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import pv_features as cfg
from redistribute import sampled_banks

GAINS=(64,96,112,120,124,126,127,128,129,130,132,136,144,160,192,224,254,318,381,508)


def layer(frame,idx,banks):
    ctx=(idx//48+1)*8192
    spans=cfg.intervals(idx%48,ctx)
    total=torch.zeros((4,len(GAINS),3),dtype=torch.double)
    best=torch.zeros(4,dtype=torch.double)
    stats=torch.zeros((4,4),dtype=torch.double)
    alternatives=torch.tensor(GAINS).float()
    for h,t in sampled_banks(frame,idx,banks,key_priors=False,integer_dots=True,whole_history=True):
        _,x,keep,d,y,vg,real,rmass,stored,_=t
        ref=float(y.square().sum(dtype=torch.double))
        stats[h]+=torch.tensor([1,len(d),ref,0.],dtype=torch.double)
        first,n=spans[h]
        if n==0:
            continue
        r=slice(first-1,first-1+n)
        x=x[r]
        assert len(x)==n
        w=stored["normal"][1][r].to(torch.int8)
        maximum=x.amax((1,2)).clamp_min(1.e-7)
        # The DMA scale only changes from 127/max(P) to g/max(P).
        # No additional rescale or change in the 129th denominator channel.
        base_num=real[r].sum(0)
        base_mass=rmass[r].sum(0)
        stats[h,3]+=float((base_mass/d).double().sum())
        loss=[]
        for g in alternatives:
            mul=g/maximum[:,None,None]
            p=(x*mul).round().clamp(0.,127.).to(torch.int8)
            z=torch.stack([torch._int_mm(a,b)for a,b in zip(p,w)])
            assert z.dtype==torch.int32
            a=(z.float()/(mul*vg))[:,keep].sum(0)-base_num
            b=(p.sum(2,dtype=torch.int32,keepdim=True).float()/mul)[:,keep].sum(0)-base_mass
            assert ((d+b)>0.).all()
            err=(a-y*b)/(d+b)
            lost=((p[:,keep]==0)*x[:,keep]/d).double().sum()
            saturated=((x[:,keep]-127./mul).clamp_min(0.)/d).double().sum()
            loss.append(torch.stack((err.square().double().sum(),lost,saturated)))
        records=torch.stack(loss)
        best[h]+=records[:,0].amin()
        total[h]+=records
    return dict(stats=stats.tolist(),span=spans,oracle=best.tolist(),scores=total.tolist())


def run():
    a=ArgumentParser()
    a.add_argument("--input",type=Path,default=Path("/states"))
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--layers",type=int,nargs="+",default=list(range(96,192)))
    a.add_argument("--banks",type=int,default=12)
    a.add_argument("--threads",type=int,default=4)
    o=a.parse_args()
    torch.set_num_threads(o.threads)
    data=dict(policy=cfg.POLICY,banks=o.banks,gains=list(GAINS),rows={})
    if o.out.exists():
        previous=json.loads(o.out.read_bytes())
        assert {**previous,"rows":{}}==data
        data=previous
    for i in o.layers:
        path=o.input/f"tail-layer-{i}.pt"
        digest=sha256(path.read_bytes()).hexdigest()
        if str(i) in data["rows"]:
            assert data["rows"][str(i)]["source"]==digest
            continue
        frame=torch.load(path,map_location="cpu",weights_only=True)
        state=layer(frame,i,o.banks)
        data["rows"][i]=dict(source=digest,**state)
        tmp=o.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,allow_nan=False))
        tmp.replace(o.out)
        print("GAINS",i,sum(n for _,n in state["span"]),flush=True)


if __name__=="__main__":
    run()
