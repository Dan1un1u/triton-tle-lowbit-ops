"""Numerical experiment on the original K640 physical 64-row banks.

Test the column-dependent sub-code thresholds from T150 on P800 operands.
Keep XPU3 QK, LUT, V rounding, denominator and all protected zones fixed.
This does not assume the native converter implements ordered dithering.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import torch
from redistribute import sampled_banks,N

WIDTHS=(64,32,16,8,4,2,1)


def thresholds(phase):
    cols=torch.arange(640)
    if phase==97:
        return 1+2*(cols*97%128)
    if phase in (12,14):
        u=cols*5%16
        return torch.where((u<2)|(u>=14),16*u+8,phase*u+128-15*phase//2)
    if phase==5:
        return (cols*5%16)*16+8
    raise ValueError(phase)


def encode(x,gain,levels,phase):
    if not phase:
        return (x*gain).round().clamp(0,levels)
    # Exact sub-code product, one round-to-nearest at the byte boundary,
    # then use the high byte. Keep nonnegative P; a 255-code option assumes
    # an ideal, free offset correction, *not* a current native instruction.
    bits=(x.double()*gain.double()*256+thresholds(phase)).round()
    return (bits/256).floor().float().clamp(0,levels)


def modes():
    for w in WIDTHS:
        yield (w,127,0)
    for w in (64,8,1):
        for phase in (0,5,12,14,97):
            for levels in (127,255):
                if not phase and levels==127:
                    continue
                yield (w,levels,phase)


def screen(frame,idx,banks):
    loss={}
    missed={}
    energy=0.
    count=0
    seen=0
    for p,x,keep,d,y,vg,real,rmass,stored,_ in sampled_banks(frame,idx,banks,key_priors=False):
        peak=x.amax(2)
        assert peak.shape==(max(N),64)
        seen+=1
        count+=int(keep.sum())
        energy+=float(y.square().sum(dtype=torch.float64))
        _,values=stored["normal"]
        visible=x[:,keep]
        for width,levels,phase in modes():
            tag=f"w{width}_b{levels}_p{phase}"
            mag=peak.view(max(N),-1,width).amax(2,keepdim=True)
            gain=(levels/mag.clamp_min(1.e-7)).expand(-1,-1,width).reshape(-1,64)[:,keep,None]
            encoded=encode(visible,gain,levels,phase)
            dn=((encoded@values)/(gain*vg)-real).cumsum(0)
            dm=(encoded.sum(-1,keepdim=True)/gain-rmass).cumsum(0)
            if tag not in loss:
                loss[tag]=torch.zeros(len(N),dtype=torch.float64)
                missed[tag]=torch.zeros(len(N),dtype=torch.float64)
            dropped=(encoded.amax(2)==0)&(peak[:,keep]>0)
            lost=(dropped*rmass[:,:,0].double()/d[:,0].double()).sum(1).cumsum(0)
            for j,k in enumerate(N):
                new_d=d+dm[k-1]
                assert torch.isfinite(new_d).all() and (new_d>0).all()
                delta=(dn[k-1]-y*dm[k-1])/new_d
                loss[tag][j]+=delta.square().sum(dtype=torch.float64)
                missed[tag][j]+=lost[k-1]
    assert energy>0 and seen>0 and count>0
    return dict(banks=seen,rows=count,energy=energy,err={t:v.tolist() for t,v in loss.items()},
                missed_mass={t:v.tolist() for t,v in missed.items()})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--banks",type=int,default=12)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--last",type=int,default=192)
    a=p.parse_args()
    assert 0<=a.rank<a.workers<=96
    torch.set_num_threads(a.threads)
    r=dict(counts=N,banks=a.banks,rank=a.rank,workers=a.workers,rows={})
    for i in range(96+a.rank,a.last,a.workers):
        frame=torch.load(a.input/f"tail-layer-{i}.pt",map_location="cpu",weights_only=True)
        r["rows"][i]=screen(frame,i,a.banks)
        a.out.write_text(json.dumps(r,allow_nan=False))
        print("P800_RESOLUTION",i,flush=True)
