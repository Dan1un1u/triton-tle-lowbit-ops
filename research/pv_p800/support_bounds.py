"""Output-cost bounds for *all* subsets of full K640 panels.

Use exactly the seven non-scored window_screen calibration datasets.
For a fixed row and a 0/1 support s, with U columns delta_N - y delta_D,
the squared output error is ||U s||^2/(D + delta_D s)^2. Bounding the
denominator over the whole cube gives two PSD quadratic forms in s.
Bounds are for the specified numerical model, not for measured BF16 writes.
"""
from argparse import ArgumentParser
import json
import hashlib
from pathlib import Path

import torch
from window_screen import choices, sample


class Envelope:
    def __init__(self,n):
        self.n=n
        self.data=torch.zeros((4,3,n,n),dtype=torch.float64)
        self.count=torch.zeros(4,dtype=torch.int64)
        self.loose=torch.zeros_like(self.count)
        self.extremes=torch.ones((4,2),dtype=torch.float64)

    def __call__(self,h,d,y,dn,dm):
        assert dn.shape==(self.n,len(d),128)
        u=dn.double()-y.double()*dm.double()
        d=d.double()
        b=dm.double()
        rmin=1.+b.clamp_max(0.).sum(0)/d
        rmax=1.+b.clamp_min(0.).sum(0)/d
        assert torch.isfinite(u).all() and torch.isfinite(rmax).all()
        self.count[h]+=len(d)
        self.loose[h]+=(rmin<=1e-8).sum()
        self.extremes[h,0]=min(self.extremes[h,0],rmin.min())
        self.extremes[h,1]=max(self.extremes[h,1],rmax.max())
        for i,ratio in enumerate((rmax,torch.ones_like(d),rmin.clamp_min(1.e-8))):
            a=(u/(d*ratio)).reshape(self.n,-1).contiguous()
            self.data[h,i].addmm_(a,a.T)

    def audit(self,rows):
        spec=choices(self.n+1)
        X=torch.zeros((len(spec),self.n),dtype=torch.float64)
        for i,(j,w) in enumerate(spec):
            X[i,j-1:j-1+w]=1.
        limits=((X@self.data)*X).sum(-1)
        errors=torch.tensor([r["loss"] for r in rows],dtype=torch.float64)
        # Original screen uses FP32 cumulative summation before subtracting
        # interval endpoints. Distinguish numerical tolerance from the bound.
        diff_lo=limits[:,0]-errors
        diff_hi=errors-limits[:,2]
        scale=torch.tensor([r["energy"] for r in rows],dtype=torch.float64)[:,None]
        denom=errors+1.e-9*scale
        assert (scale>0).all() and all(r["rows"]==int(c)for r,c in zip(rows,self.count))
        violation=torch.stack((diff_lo,diff_hi)).clamp_min(0.)
        violation[1,self.loose>0]=0.
        rel=float((violation/denom).amax())
        assert rel<=.005,rel
        return dict(counts=self.count.tolist(),loose=self.loose.tolist(),ratio=self.extremes.tolist(),
             checked=errors.numel(),violation=rel,energies=scale.flatten().tolist())


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--input",type=Path,required=True)
    a.add_argument("--name",required=True)
    a.add_argument("--root",type=Path,required=True,help="Original window_screen control files")
    a.add_argument("--threads",type=int,default=4)
    a.add_argument("--layers",nargs="+",type=int,default=list(range(96,192)))
    ns=a.parse_args()
    torch.set_num_threads(ns.threads)
    ref=ns.root/(ns.name+".json")
    previous=json.loads(ref.read_bytes())
    assert previous["banks"]==32
    result=dict(rows={},source=hashlib.sha256(ref.read_bytes()).hexdigest(),banks=32)
    prefix=Path("forms-"+ns.name)
    prefix.mkdir(exist_ok=True)
    meta=prefix/"bounds.json"
    if meta.is_file():
        old=json.loads(meta.read_bytes())
        assert {**old,"rows":{}}==result
        result=old
    for idx in ns.layers:
        path=prefix/(str(idx)+".bin")
        if str(idx) in result["rows"]:
            assert result["rows"][str(idx)]["digest"]==hashlib.sha256(path.read_bytes()).hexdigest()
            continue
        frame=torch.load(ns.input/f"tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
        calc=Envelope((frame["k"].shape[1]-8192)//640-1)
        rows=sample(frame,idx,32,observe=calc)
        for i,(actual,expected) in enumerate(zip(rows,previous["rows"][str(idx)])):
            assert actual["rows"]==expected["rows"],(i,actual["rows"],expected["rows"])
            assert abs(actual["energy"]-expected["energy"])<=1e-6*expected["energy"],(i,actual["energy"],expected["energy"])
            x,y=(torch.tensor(row["loss"],dtype=torch.float64)for row in (actual,expected))
            assert torch.allclose(x,y,rtol=1.e-5,atol=1.e-12)
        entry=calc.audit(rows)
        buf=calc.data.numpy().astype("<f8").tobytes()
        entry["digest"]=hashlib.sha256(buf).hexdigest()
        path.write_bytes(buf)
        result["rows"][idx]=entry
        temp=prefix/"tmp"
        temp.write_text(json.dumps(result,allow_nan=False))
        temp.replace(meta)
        print("ENVELOPE",ns.name,idx,max(entry['loose']),entry['violation'],flush=True)
