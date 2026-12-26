"""Offline feasibility screen on actual sorted K640 rows using physical P (not normalized)."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import torch
from pv_rounding import fast_weights


def energy(x):
    return float(x.float().square().sum(dtype=torch.float64))


def panel_set(frame, state, banks):
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    order=layout[torch.argsort(state["inverse"].flatten().long())].view(-1,64)
    q,k,v,qs,ks=(frame[key] for key in ("q","k","v","qs","ks"))
    anchors=state["center"].view(-1,64)
    assert torch.equal(anchors,anchors[:,:1].expand_as(anchors))
    columns=torch.arange(32768)[None,:]
    for h in range(4):
        values=v[h].half().float()
        prefix=values[256:8192]
        for b in range(banks):
            # Rotate across banks rather than measuring only the middle anchors.
            window=(13*b+3*h)%16
            segment=(5*b+2*h+b//16)%8
            band=(b+3*h+b//8)%8
            j=(window*32+h*8+segment)*8+band
            row=order[j]
            pos=row%8192+24576
            assert (row//65536==h).all() and int(pos.min())//64==int(pos.max())//64
            end=int(pos.min())//512*512
            raw=q.view(-1,128)[row].float()@k[h].float().T
            gain=float(state["factors"][h])
            live=columns<=pos[:,None]
            causal=columns>=end
            p=fast_weights(raw,qs.flatten()[row,None],ks[h].view(1,-1),anchors[j,:,None],
                           causal,math.log(gain),live)
            p[:,end:]*=gain
            assert torch.isfinite(p).all() and p.sum(1).min()>0
            yield h,band,end,p,values,prefix


def experiment(idx,banks):
    frame=torch.load(f"/input/tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
    state=torch.load(f"/states/state-{idx}.pt",map_location="cpu",weights_only=True)
    sums=defaultdict(lambda:[0.]*5)
    shape=[]
    gains=2.**torch.arange(-4,20,2)
    for h,band,end,p,y,t in panel_set(frame,state,banks):
        mass=p.sum(1,keepdim=True)
        ref=(p@y)/mass
        norm=energy(ref)
        c=t.mean(0)
        scale=t.abs().amax(0).clamp_min(1.e-6)*1.4/127
        vcode=((y-c)/scale).round().clamp(-127,127)
        for first,last in ((1,0),(1,4),(4,10)):
            lo=first*640
            hi=(end//640-last)*640
            pa=p[:,lo:hi].contiguous()
            length=pa.size(1)
            value=y[lo:hi]
            residual=(vcode[lo:hi]*scale).contiguous()
            v32=(value*32).round().clamp(-128,127)/32.
            fixed=p@y-pa@value
            frozen_mass=mass-pa.sum(1,keepdim=True)
            def emit(label,estimate,coverage=1.,x=pa):
                name=f"{first}-{last}/{label}"
                d=sums[name]
                d[0]+=energy(estimate-ref)
                d[1]+=norm
                d[2]+=coverage*length/end
                d[3]+=1
                d[4]+=energy((x.sum(1,keepdim=True)-pa.sum(1,keepdim=True))/mass)
            def test(name,prob):
                d=prob.sum(1,keepdim=True)
                md=(frozen_mass+d).clamp_min(1.e-20)
                approx=prob@residual
                emit(name+"/code",(fixed+approx+d*c)/md,x=prob)
                emit(name+"/true",(fixed+approx+(mass-frozen_mass)*c)/mass,x=prob)
                emit(name+"/v32",(fixed+prob@v32)/md,x=prob)
            n=length//640
            w=pa.view(64,n,640)
            if first==1 and last==0:
                mx=w.amax(-1)
                shape.append([h,band,float(mx.amax()),float(mx.mean()),float(pa.mean()),
                              float(torch.quantile((pa.sum(1,keepdim=True)/mass).flatten(),.5))])
                for i in gains.tolist():
                    test(f"gain{float(i):g}",(pa*i).round().clamp_max(127.)/i)
            for group in (64,16,4,1):
                wv=w.view(64//group,group,n,640)
                peak=wv.amax((1,3),keepdim=True).clamp_min(1.e-8)
                for stretch in [1.,1.125]:
                    step=peak/(stretch*127)
                    u=wv/step
                    q=u.round().clamp_max(127)
                    test(f"dyn{group}x{stretch:g}",(q*step).view_as(pa))
                    if first==1 and last==0 and stretch==1:
                        for offset in (.03,.1):
                            test(f"bias{group}x{offset:g}",((u+offset).round().clamp_max(127)*step).view_as(pa))
                        phase=torch.arange(640)[None,None,None,:].remainder(16)/16-.46875
                        test(f"phase{group}",((u+phase).round().clamp(0,127)*step).view_as(pa))
        if band==0: print("GAIN",idx,h,band,end,flush=True)
    return {"panel_stats":shape, "l2":{tag:[math.sqrt(a/b),c/d,math.sqrt(m/(64*d))]
                                        for tag,(a,b,c,d,m) in sums.items()}}


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--banks",type=int,default=8)
    parsed=args.parse_args()
    torch.set_num_threads(5)
    data={}
    for idx in (144,191):
        data[idx]=experiment(idx,parsed.banks)
        Path("gain.json").write_text(json.dumps(data,indent=2))
