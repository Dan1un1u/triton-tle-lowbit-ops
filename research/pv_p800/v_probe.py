"""Practical V precision for a guarded history range, with fixed and per-channel scaling."""
import json
from pathlib import Path
import torch
from gain_sweep import panel_set,energy


def run(ix):
    a=torch.load(f"/input/tail-layer-{ix}.pt",map_location="cpu",weights_only=True)
    b=torch.load(f"/states/state-{ix}.pt",map_location="cpu",weights_only=True)
    t=a["v"][:,256:8192].float()
    print(ix,"scale",t.abs().amax((1,2)).tolist(),"sd",t.std((1,2)).tolist(),"peak",t.abs().amax(1).median(-1).values.tolist())
    data={}
    for h,band,end,p,v,z in panel_set(a,b,32):
        shift=z.mean(0)
        for n in (2,4,6,8,12,18,24):
            r=slice(640,640*(n+1))
            w=p[:,r].view(64,n,640)
            peak=w.amax((0,2),keepdim=True)
            scale=127/peak.clamp_min(1.e-7)
            w1=((w*scale).round().clamp(0,127)/scale).view(64,-1)
            mass=p.sum(1,keepdim=True)
            val=v[r]
            target=(p@v)/mass
            norm=energy(target)
            fixed=p@v-p[:,r]@val
            new=mass+(w1-p[:,r]).sum(1,keepdim=True)
            def add(name,estimated):
                d=data.setdefault(f"{n}/{name}",[0.,0.,0.,0.])
                d[0]+=energy((fixed+w1@estimated)/new-target)
                d[1]+=norm
                d[2]+=n*640/end
                d[3]+=1
            def test(name,f,center=0.):
                add(name,((val-center)*f).half().float().round().clamp(-128,127)/f+center)
            add("p_only",val)
            for factor in (8.,16.,32.,64.,96.,127.,256.,512.,1024.):
                test(str(int(factor)),factor)
            for name,level in [("head_pre",z.abs().amax()*1.1), ("channel",z.abs().amax(0)*1.4)]:
                test(name,127./level)
                test(name+"_center",127./level,shift)
    return {k: [(err/norm)**.5,frac/items] for k,(err,norm,frac,items) in data.items()}


torch.set_num_threads(5)
results={}
for i in (144,191):
    results[i]=run(i)
    Path("v_probe.json").write_text(json.dumps(results,indent=2))
