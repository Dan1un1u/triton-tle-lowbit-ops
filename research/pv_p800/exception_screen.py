"""How many separately encoded weight outliers would a K640 panel need?

A deliberately optimistic numerical screen. Simulate exact restoration of
clipped weight residuals using the same INT8 values and corrected denominator.
Compare pure clipping to separate the benefit of the extra correction.
The lookup, construction and matrix processing of the corrections are not free
on a real processor. No latency or end-to-end quality claim is made.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from redistribute import sampled_banks, N

CAPS=(0,1,4,16,64,256,1024)
PANEL=(64,640)


def layer(frame,idx,banks):
    columns=[n-1 for n in N]
    methods={str(k):torch.zeros((2,len(N)),dtype=torch.double) for k in CAPS}
    work={str(k):torch.zeros((len(N),6),dtype=torch.double) for k in CAPS}
    reference,rows,issued=0.,0,0
    for _,x,keep,d,y,vg,real,rmass,stored,_ in sampled_banks(
            frame,idx,banks,key_priors=False,integer_dots=True):
        assert tuple(x.shape)==(24,*PANEL)
        assert torch.isfinite(x).all() and (x>=0.).all()
        w=stored["normal"][1].to(torch.int8)
        wq=w.float()/vg
        assert w.shape==(24,640,128)
        maxima=x.flatten(1).topk(max(CAPS)+1,dim=1,sorted=True).values
        reference+=float(y.square().sum(dtype=torch.float64))
        rows+=len(d)
        issued+=1
        for k in CAPS:
            threshold=maxima[:,k,None,None].clamp_min(1.e-7)
            step=127./threshold
            code=(x*step).round_().clamp_(0.,127.).to(torch.int8)
            z=torch.stack([torch._int_mm(a,b) for a,b in zip(code,w)])
            assert z.dtype==torch.int32
            # Only tail values contribute beyond the end of the codebook.
            # When saturated, code 127 is exactly threshold in real arithmetic.
            over=x>threshold
            residual=(x-threshold).clamp_min_(0.)
            assert (over.sum((1,2))<=k).all()
            assert (code[over]==127).all()
            core=z.float()/(step*vg)
            mass=code.int().sum(2,keepdim=True).float()/step
            aux=residual@wq if k else torch.zeros_like(core)
            add=residual.sum(2,keepdim=True)
            for j,(num,wd) in enumerate(((core,mass),(core+aux,mass+add))):
                dn=(num[:,keep]-real).cumsum(0)[columns]
                dm=(wd[:,keep]-rmass).cumsum(0)[columns]
                assert ((d+dm)>0.).all()
                error=(dn-y*dm)/(d+dm)
                methods[str(k)][j]+=error.square().sum((1,2),dtype=torch.double)
            p=x[:,keep]/d
            footprint=torch.stack((over.sum((1,2)),over.any(1).sum(1),over.any(2).sum(1),
                  (p*(code[:,keep]==0)).sum((1,2)),p.sum((1,2)),
                  (residual[:,keep]/d).sum((1,2))),1)
            work[str(k)]+=footprint.double().cumsum(0)[columns]
    return dict(rows=rows,energy=reference,banks=issued,errors={k:v.tolist()for k,v in methods.items()},
                work={k:v.tolist()for k,v in work.items()})


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--input",type=Path,default=Path("/states"))
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--layers",nargs="+",type=int,default=list(range(96,192)))
    a.add_argument("--threads",type=int,default=4)
    a.add_argument("--banks",type=int,default=12)
    o=a.parse_args()
    torch.set_num_threads(o.threads)
    data=dict(banks=o.banks,counts=list(N),limits=list(CAPS),layers={})
    if o.out.exists():
        saved=json.loads(o.out.read_bytes())
        assert {**saved,"layers":{}}==data
        data=saved
    for i in o.layers:
        f=o.input/f"tail-layer-{i}.pt"
        digest=sha256(f.read_bytes()).hexdigest()
        if str(i) in data["layers"]:
            assert data["layers"][str(i)]["source"]==digest
            continue
        stats=layer(torch.load(f,map_location="cpu",weights_only=True),i,o.banks)
        data["layers"][str(i)]=dict(source=digest,**stats)
        tmp=o.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,allow_nan=False))
        tmp.replace(o.out)
        print("EXCEPTIONS",i,stats["rows"],stats["banks"],
              [round((e[1][-1]/stats["energy"])**.5,5) for e in stats["errors"].values()],flush=True)


if __name__=="__main__":
    main()
