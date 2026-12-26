"""Screen group protection on real *physical* EW outputs, outside timing.

Estimate the V quantization SNR using the first chunk only. Dynamics of P
inside a tile are intentionally not used to choose the per-head coverage.
Covers entire cohorts sampled before de-permutation. 'ideal' adds a true mass
reduction. 'free' removes the unit column's 127 bound on the V gain. Neither
is an implemented K640 mode.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from gain_sweep import panel_set, energy


def screen(index,banks):
    a=torch.load(f"/input/tail-layer-{index}.pt",map_location="cpu",weights_only=True)
    b=torch.load(f"/states/state-{index}.pt",map_location="cpu",weights_only=True)
    groups=[defaultdict(lambda:[0.,0.]) for _ in range(4)]
    meta={}
    for h,band,end,p,v,prefix in panel_set(a,b,banks):
        full=math.floor(112/max(float(prefix.abs().max()),1.e-5))
        gain=max(1,min(full,127))
        if h not in meta:
            noise=(prefix-(prefix*gain).round().clamp_(-128,127)/gain).norm()/prefix.norm()
            meta[h]=dict(peak=float(prefix.abs().max()),gain=gain,prefix_noise=float(noise))
        ref=p@v
        total=p.sum(1,keepdim=True)
        y=ref/total
        weight=energy(y)
        for start,n in [(1,32),(7,24)]:
            hi=(start+n)*640
            if hi>end:
                continue
            region=slice(start*640,hi)
            w=p[:,region].view(64,n,640).transpose(0,1).contiguous()
            t=v[region].view(n,640,128)
            peak=w.amax((1,2),keepdim=True).clamp_min_(1.e-7)
            scaled=(w*(127./peak)).round().clamp_(0,127)/(127./peak)
            true=w@t
            center=prefix.mean(0)
            step=(prefix-center).abs().amax(0).clamp_min_(1.e-6)*1.4/127.
            variants={"head":(t*gain).round().clamp_(-128,127)/gain,
                      "free":(t*full).round().clamp_(-128,127)/full,
                      "center":((t-center)/step).round().clamp_(-128,127)*step+center,
                      "fp":t}
            dm=(scaled-w).sum(-1,keepdim=True).cumsum(0)
            for method,approx in variants.items():
                dy=(scaled@approx-true).cumsum(0)
                for j in [1,2,3,4,6,8,12,16,n]:
                    for name,d in (("ideal",total),("coded",total+dm[j-1])):
                        err=energy((ref+dy[j-1])/d.clamp_min(1.e-26)-y)
                        val=groups[h][f"{start}_{j}/{method}/{name}"]
                        val[0]+=err
                        val[1]+=weight
    return [{"head":h,**meta[h],"rows":64*banks,
             "error":{k:math.sqrt(x/y) for k,(x,y) in values.items()}}
            for h,values in enumerate(groups)]


if __name__=="__main__":
    torch.set_num_threads(4)
    data={}
    for idx in (144,191):
        data[idx]=screen(idx,32)
        for row in data[idx]:
            print(idx,row["head"],row["gain"],round(row["prefix_noise"],4),
                  [round(row["error"][f"1_{n}/head/coded"],4) for n in (1,2,3,4,8,12,32)])
        Path("headwise.json").write_text(json.dumps(data,indent=2))
