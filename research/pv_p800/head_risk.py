"""Fit inputs for a one-V-plane solution on unscored prompt families.

The old task maps eight Q heads to the same temporal band. This diagnostic
collects per-Q-head prefix damage before needing to change the code layout.
We leave the five peak-sorted layers untouched. Output contains no Q/K/V.
"""
from pathlib import Path
import argparse
import math
import json
import torch
from pv_rounding import fast_weights

SORTED={2,4,10,14,22}
OPTIONS=[0,1,2,3,4,6,8,10,12,16,20,24]


def estimate(state,layer,groups):
    q,k,v,qs,ks=(state[key] for key in ("q","k","v","qs","ks"))
    ctx=k.size(1)
    assert ctx in (24576,32768)
    centers=state["center"].view(16,4,8,8,64)
    assert torch.equal(centers,centers[...,:1].expand_as(centers))
    assert torch.equal(state["inverse"].view(-1).long(),torch.arange(q.shape[0]*q.shape[1]))
    flags=torch.zeros((32,64),dtype=torch.bool)
    for w,tiles in state["repair_plan"]:
        for h,t in tiles:
            flags[h,w//128+t]=True
    indices=torch.arange(ctx)[None,:]
    opts=torch.tensor(OPTIONS[1:])-1
    n=max(OPTIONS)
    seg=slice(640,(n+1)*640)
    result=[]
    for h in range(4):
        vf=v[h].half().float()
        vg=max(1,min(127,math.floor(112./max(1.e-5,float(vf[256:8192].abs().max())))))
        vv=vf[seg].reshape(n,640,128)
        vc=(vv*vg).round().clamp(-128,127)/vg
        gain=math.log(float(state["factors"][h]))
        key=k[h].float().T.contiguous()
        scores=torch.zeros((8,len(OPTIONS)),dtype=torch.float64)
        for sample in range(groups):
            win=(5*sample+h*3+layer)%16
            part=(3*sample+5*h+layer//4)%8
            start=win*512+part*64
            pre=ctx-8192+win*512
            anchor=centers[win,h,part,:,0].float().repeat_interleave(64)
            heads=slice(8*h,8*h+8)
            a=q[heads,start:start+64].reshape(512,128).float()
            aq=qs.reshape(32,8192)[heads,start:start+64].reshape(512,1)
            loc=torch.arange(64).repeat(8)+start+ctx-8192
            p=fast_weights(a@key,aq,ks[h,None,:],anchor[:,None],indices>=pre,gain,indices<=loc[:,None])
            p[:,pre:]*=math.exp(gain)
            live=~flags[heads,start//128].repeat_interleave(64)
            p[~live]=0.
            den=p.sum(1,keepdim=True)
            den[~live]=1.
            assert torch.isfinite(p).all() and den.min()>0
            ref=(p@vf)/den
            scores[:,0]+=ref.view(8,64,128).square().sum((1,2),dtype=torch.float64)
            for h8 in range(8):
                sl=slice(h8*64,(h8+1)*64)
                if not live[sl.start]:
                    continue
                pv=p[sl,seg].reshape(64,n,640).transpose(0,1).contiguous()
                mult=127./pv.amax((1,2),keepdim=True).clamp_min(1.e-7)
                pq=(pv*mult).round().clamp(0.,127.)/mult
                dn=(pq@vc-pv@vv).cumsum(0)[opts]
                dm=(pq-pv).sum(-1,keepdim=True).cumsum(0)[opts]
                diff=(dn-dm*ref[sl])/(den[sl]+dm).clamp_min(1.e-20)
                scores[h8,1:]+=diff.square().sum((1,2),dtype=torch.float64)
        result.append(scores.tolist())
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",nargs="+",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--groups",type=int,default=3)
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    torch.set_num_threads(3)
    rows={}
    active=[i for i in range(96,192) if i%48 not in SORTED]
    for root in a.inputs:
        rows[root.name]={}
        for i in active[a.rank::a.workers]:
            state=torch.load(root/f"tail-layer-{i}.pt",map_location="cpu",weights_only=True)
            rows[root.name][i]=estimate(state,i,a.groups)
            tmp=a.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(groups=a.groups,options=OPTIONS,rows=rows),allow_nan=False))
            tmp.replace(a.output)
            print("HEAD_RISK",root.name,i,flush=True)
