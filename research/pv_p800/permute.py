"""Isolate the numerical benefit of ordering whole panels, pages or keys.

Only the V/P quantization error changes. Does not measure sorting overhead.
The ideal_* arms are optimistic and non-causal in scheduling, never deployed.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import math

import torch

from pv_rounding import fast_weights


def orders(h,q,qs,k,ks,ctx):
    # Restrict all permutations to the completely visible, whole old panels.
    n=(ctx-8192)//640-1
    loc=slice(640,(n+1)*640)
    weight=k[h,loc].float().T
    scale=ks[h].reshape(-1)[loc].float()
    ids=torch.arange(n*640)
    result={'original':ids}
    for width in (640,128,16,1):
        def rank(name,x,level=width):
            blocks=x.view(-1,level).mean(1)
            idx=torch.argsort(blocks, stable=True)
            result[name+str(level)]=ids.view(-1,level)[idx].flatten()
        rank('ks',scale)
        rank('norm',scale*weight.square().sum(0).sqrt())
        rank('random',torch.rand_like(scale))
    for size in (1,8):
        # Per shared KV group 8/64 positions, independent of observed loss.
        rows=torch.arange(8)*8192+65536*h
        pos=(torch.arange(size)*8192//size+357)[None,:]
        probes=(rows[:,None]+pos).flatten()
        score=q.reshape(-1,128)[probes].float()@weight
        score=score*scale[None,:]*qs.flatten()[probes,None]
        score=score-score.mean(1,keepdim=True)
        for name,val in ((f'mean{size}_',score.mean(0)),(f'max{size}_',score.amax(0)),
                         (f'energy{size}_',torch.logsumexp(score,0))):
            for width in (640,128,1):
                rank(name,val,width)
    return n,result


def evaluate(path, bank_count):
    sample=torch.load(path,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(sample[name] for name in ("q","k","v","qs","ks"))
    ctx=k.shape[1]
    assert ctx in (24576,32768)
    anchors=sample["center"].reshape(-1,64)
    assert torch.equal(anchors,anchors[:,0:1].expand_as(anchors))
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    banks=layout[torch.argsort(sample["inverse"].flatten().long())].view(-1,64)
    protected=torch.zeros((32,64),dtype=torch.bool)
    for w,tiles in sample["repair_plan"]:
        for h,t in tiles:
            protected[h,w//128+t]=True
    col=torch.arange(ctx)[None,:]
    metrics=defaultdict(lambda:torch.zeros(4,dtype=torch.float64))
    for head in range(4):
        gain=float(sample["factors"][head])
        value=v[head].half().float()
        vg=max(1,min(127,math.floor(112./max(1e-5,float(value[256:8192].abs().max())))))
        vint=(value*vg).round().clamp(-128,127)/vg
        weight=k[head].float().T.contiguous()
        n,keys=orders(head,q,qs,k,ks,ctx)
        vs=vint[640:640+n*640]
        values=value[640:640+n*640]
        for b in range(bank_count):
            win=(b*11+head*3+1)%16
            i=win*256+head*64+(b*19+head*3)%64
            rows=banks[i]
            assert (rows//65536==head).all()
            live=~protected[rows//8192,rows%8192//128]
            if not live.any():
                continue
            boundary=ctx-8192+win*512
            mat=q.reshape(-1,128)[rows].float()@weight
            p=fast_weights(mat,qs.flatten()[rows,None],ks[head,None,:],anchors[i,0],
                           col>=boundary,math.log(gain),col<=(ctx-8192+rows%8192)[:,None])
            p[:,boundary:]*=gain
            p[~live]=0
            d=p.sum(1,keepdim=True)
            d[~live]=1.
            assert torch.isfinite(p).all() and d.min()>0
            num=p@value
            ideal=num/d
            norm=ideal.square().sum(dtype=torch.float64)
            raw=p[:,640:640+n*640]
            def test(name,ids):
                w=raw[:,ids].view(64,n,640).transpose(0,1).contiguous()
                vv=vs[ids].view(n,640,128)
                ref=values[ids].view_as(vv)
                gain=127/w.amax((1,2),keepdim=True).clamp_min(1e-7)
                quant=(w*gain).round().clamp(0.,127.)/gain
                dn=(quant@vv-w@ref).cumsum(0)
                dm=(quant.sum(-1,keepdim=True)-w.sum(-1,keepdim=True)).cumsum(0)
                mass=w.sum(-1,keepdim=True).cumsum(0)
                for span in (2,4,8,12,16,n):
                    da=dn[span-1]
                    db=dm[span-1]
                    delta=(da-db*ideal)/(d+db).clamp_min(1.e-20)
                    m=metrics[f"{name}_{span}"]
                    m[0]+=delta.square().sum(dtype=torch.float64)
                    m[1]+=norm
                    m[2]+=(mass[span-1]/d).sum()
                    m[3]+=live.sum()
            for name,idx in keys.items():
                test(name,idx)
            # Offline ceiling only. This would require scanning P before PV.
            for label,val in (('ideal_max',raw.amax(0)),('ideal_mass',(raw/d).sum(0))):
                test(label,torch.argsort(val,stable=True))
    return {k:v.tolist() for k,v in metrics.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,default=Path("/states/fast2/live-tensors"))
    parser.add_argument("--banks",type=int,default=8)
    parser.add_argument("--layers",type=int,nargs="+",default=list(range(48)))
    parser.add_argument("--file",type=Path,default=Path("permutation.json"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(800)
    result={}
    for layer in args.layers:
        result[layer]=evaluate(args.input/f"tail-layer-{144+layer}.pt",args.banks)
        args.file.write_text(json.dumps(result,allow_nan=False))
        print("PERMUTE",layer)
