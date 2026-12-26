"""Sweep a constant recovery ratio for coded numerator AND mass.

Only non-scored prompts. All candidates encode the same P and V bytes.
Within one interval, squared error is a scalar rational function per row.
The ratio 0 is omission and ratio 1 recovers the original estimator.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

RATIOS=(0.,.875,1.,1.0625,1.125,1.25,1.375,1.5,1.75,2.)


class Sweep:
    def __init__(self,width):
        import torch
        self.ratios=torch.tensor(RATIOS,dtype=torch.double)[:,None,None]
        self.cost=torch.zeros((4,len(RATIOS),width),dtype=torch.double)
        self.invalid=torch.zeros_like(self.cost,dtype=torch.bool)

    def __call__(self,h,w,d,y,dn,dm,qn,qm,first,stop):
        import torch
        def windows(vec):
            p=torch.cat((torch.zeros_like(vec[:1]),vec.cumsum(0)))
            return (p.index_select(0,stop)-p.index_select(0,first)).double()
        # y is the FP32 reference output including the protected panels.
        # v: error numerator at r=1. u: differential when scaling all
        # retained integer panels. Retain the cross term and the varying
        # denominator. Different panels cannot be scored independently.
        v=windows(dn-dm*y)
        u=windows(qn-qm*y)
        m=windows(dm).squeeze(-1)+d.flatten().double()
        b=windows(qm).squeeze(-1)
        t=self.ratios-1.
        weight=m+t*b
        err=v.square().sum(-1)+2*t*(v*u).sum(-1)+t.square()*u.square().sum(-1)
        err=err.clamp_min(0.)/weight.clamp_min(1.e-16).square()
        self.invalid[h]|=((weight<=0.)|~err.isfinite()).any(-1)
        self.cost[h]+=err.sum(-1)


def sweep(root,target,out,slots):
    import torch
    from window_screen import sample, choices
    record=dict(ratios=RATIOS,target=target,banks=32,integer_dots=True,rows={},
                lengths={n:choices(n) for n in (25,38)})
    assert not out.exists()
    for index in slots:
        assert 96<=index<192 and index not in record["rows"]
        path=root/f"tail-layer-{index}.pt"
        state=torch.load(path,map_location="cpu",weights_only=True)
        n=25 if index<144 else 38
        observer=Sweep(len(choices(n)))
        row=sample(state,index,32,target=target,integer_dots=True,recovery=observer)
        for h,v in enumerate(row):
            mask=observer.invalid[h,RATIOS.index(1.)]
            plain=torch.tensor(v["loss"],dtype=torch.double)
            measured=observer.cost[h,RATIOS.index(1.)]
            assert torch.allclose(measured[~mask],plain[~mask],atol=1.e-11,rtol=3.e-6)
            v["curve"]=observer.cost[h].masked_fill(observer.invalid[h],1.e30).tolist()
        record["rows"][index]=dict(input=sha256(path.read_bytes()).hexdigest(),heads=row)
        if len(record["rows"])%8==0 or index==slots[-1]:
            out.write_text(json.dumps(record,allow_nan=False))
        print("PV_RECOVERY",index,flush=True)


if __name__=="__main__":
    import torch
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("/states"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--slots",nargs="+",type=int,default=list(range(96,192)))
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--target",type=int,choices=(127,192),default=127)
    opt=p.parse_args()
    torch.set_num_threads(opt.threads)
    sweep(opt.input,opt.target,opt.out,opt.slots)
