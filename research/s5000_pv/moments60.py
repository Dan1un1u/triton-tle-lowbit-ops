"""Causal E4M3 scale grid and affine recovery study on recorded Q/K/V.

Diagnostic, not a speed or compliance measurement. Fit V on [64,8192)
only. Every arm reuses the same P, unrounded denominator, context, head,
causal suffix and FP16 first page as the P/V factorial study.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from envelope51 import choose
from factorial import probability
from phase59 import statistics, PHASES, MASS
from reference import f8


def codes(v,layer):
    c,base,_,factor,_=choose(v[:8192],layer==0)
    d=base*factor
    train=v[64:8192]
    stats=statistics(train-c,d)
    assert not stats[:,2].any()
    selector={"plain":torch.zeros(128,dtype=torch.long)}
    for m in MASS:
        selector["m"+str(m)]=(stats[:,0]+(m-1)*stats[:,1]).argmin(0)
    out={}
    for key,index in selector.items():
        step=d*torch.exp2(index.float()/PHASES)
        x=f8((v-c)/step)
        out[key]=(x,step,c)
        if key not in ("plain","m64"):
            continue
        # Correct only the representation decoded at the end. Preserve x.
        # The protected rows use the corrected coordinates to maintain
        # their full-precision values as far as the half casts permit.
        xp=x[64:8192]
        vx=xp*step
        bias=(train-c-vx).mean(0)
        out[key+"_center"]=(x,step,c+bias)
        z=vx-vx.mean(0)
        spread=z.square().sum(0)
        numer=(z*(train-train.mean(0))).sum(0)
        slope=(numer/spread.clamp(min=1.e-20)).clamp(.96875,1.03125)
        slope=torch.where(spread>1.e-12,slope,1.)
        out[key+"_fit"]=(x,step*slope,train.mean(0)-vx.mean(0)*slope)
    return out


def study(h,n=128,m=32,seed=261227):
    layer,ctx=h["layer"],h["context"]
    assert torch.equal(h["page_ids"],h["table"][0,:ctx//64])
    v=h["v"].reshape(ctx,4,128).float()*h["v_scale"].reshape(ctx,4,1)
    k=h["k"].reshape(ctx,4,128).float()
    sk=h["k_scale"].reshape(ctx,4)*(h["softmax_scale"]*math.log2(math.e))
    q=h["q"][-8192:].float()
    qs=h["q_scale"][-8192:].float()
    ids=np.sort(np.random.default_rng(seed).choice(8192-m,n,replace=False))
    ids=np.r_[ids,np.arange(8192-m,8192)]
    stats={}
    for kv in range(4):
        v0=v[:,kv].contiguous()
        arms=codes(v0,layer)
        _,d0,c0=arms["plain"]
        vh=((v0-c0)/d0).half().float()
        kt=k[:,kv].contiguous().T
        for start in range(0,8192,480):
            rows=torch.as_tensor(ids[(ids>=start)&(ids<start+480)])
            if not len(rows):
                continue
            end=(start+ctx-8192)//64*64
            hslice=slice(8*kv,8*(kv+1))
            pos=(rows+ctx-8192).repeat_interleave(8)
            ph,pe,raw,tail,stop,*_=probability(
                q[rows,hslice].reshape(-1,128),qs[rows,hslice].reshape(-1,1),kt,sk[:,kv],pos,end)
            boundary=lambda t:torch.cat((t[:64],t[end:stop]))
            ref=((tail@boundary(vh))+(ph@vh[64:end]))*d0+c0
            assert torch.isfinite(ref).all()
            is_last=(pos>=ctx-m).float()[:,None]
            def add(label,delta):
                norms=delta.square().sum(1,keepdim=True)
                stats.setdefault(label,torch.zeros(2,dtype=torch.float64))
                stats[label]+=torch.stack(((norms*(1-is_last)).sum(),(norms*is_last).sum())).double()
            add("norm",ref)
            small=boundary(v0)
            history={}
            for key,(x,d,c) in arms.items():
                if id(x) not in history:
                    history[id(x)]=pe@x[64:end]
                a=history[id(x)]
                e=((small-c)/d).half().float()
                y=(tail@e+a)*d+c
                add(key,y-ref)
                assert torch.isfinite(y).all()
    return dict(layer=layer,ctx=ctx,random_n=n,final_n=m,seed=seed,
                ss={k:v.tolist() for k,v in stats.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--ctx",nargs="+",type=int,default=[32768,16384,24576])
    parser.add_argument("--layers",nargs="+",type=int,default=list(range(48)))
    args=parser.parse_args()
    torch.set_num_threads(4)
    with args.output.open("x") as f:
        for ctx in args.ctx:
            for layer in args.layers:
                if layer in (4,14,45):
                    continue
                item=torch.load(f"/fixtures/prefill-kv{ctx}-layer{layer}.pt",
                                map_location="cpu",weights_only=True)
                assert (item["layer"],item["context"])==(layer,ctx)
                z=study(item)
                print(json.dumps(z,allow_nan=False),file=f,flush=True)
                print(ctx,layer,flush=True)
