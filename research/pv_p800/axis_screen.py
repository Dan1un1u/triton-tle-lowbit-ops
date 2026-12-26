"""Compare only the PV quantizer on matched P800 windows; not a speed test.

Hold the LUT exposure, QK, first panel, remainder, guards, and input V fixed.
Rows are 64-lane physical banks. Test the two axes separately before paying
for additional EW or DMA/DS steps. No scoring prompts or downstream labels.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import math

import torch

from pv_rounding import fast_weights


def make(n, borders=(2, 4, 8, 12, 16)):
    return [i for i in borders if i<n]+[n]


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
            n=boundary//640-1
            segment=slice(640,(n+1)*640)
            x=p[:,segment].view(64,n,640).transpose(0,1).contiguous()
            v0=value[segment].view(n,640,128)
            vf=vint[segment].view_as(v0)
            m0=x.sum(-1,keepdim=True)
            nx=x@v0
            norm=ideal.square().sum(dtype=torch.float64)
            def compare(tag,codes,fp_values=False,stabilize=1.):
                # Each subblock has its own multipler. These variants are
                # priced only by subsequent device tests, not this screen.
                nm=codes@(v0 if fp_values else vf)
                dn=(nm*stabilize-nx).cumsum(0)
                dm=(codes.sum(-1,keepdim=True)*stabilize-m0).cumsum(0)
                for count in make(n):
                    scale='all' if count==n else count
                    a=dn[count-1]
                    b=dm[count-1]
                    delta=(a-b*ideal)/(d+b).clamp_min(1e-20)
                    rec=metrics[f"{tag}_{scale}"]
                    rec[0]+=delta.square().sum(dtype=torch.float64)
                    rec[1]+=norm
                    rec[2]+=(a/d).square().sum(dtype=torch.float64)
                    rec[3]+=(b*ideal/d).square().sum(dtype=torch.float64)
            compare("v_only",x)
            for r,c in ((64,640),(64,320),(64,128),(32,640),(16,640),(8,640),(4,640),(1,640)):
                groups=x.view(n,64//r,r,640//c,c)
                step=groups.amax((2,4),keepdim=True).clamp_min(1e-7)/127.
                coded=((groups/step).round().clamp(0.,127.)*step).reshape_as(x)
                compare(f"r{r}k{c}",coded)
                if r!=64 or c!=640:
                    continue
                compare("p_only",coded,True)
                for g in (1.025,1.05,1.10,1.2):
                    compare(f"restore{g}",coded,stabilize=g)
                for replica in (2,4):
                    # Reuse maximum across consecutive 64x640 tiles.
                    pk=step.view(-1)
                    pk=torch.nn.functional.pad(pk,(0,(-n)%replica))
                    s=pk.view(-1,replica).amax(1).repeat_interleave(replica)[:n,None,None]
                    compare(f"reuse{replica}",(x/s).round().clamp(0.,127.)*s)
                t=step.view(n,1,1)
                for bias in (.125,.25):
                    compare(f"round{bias}",(x/t+bias).round().clamp(0.,127.)*t)
                for size in (1,4,8,16,64):
                    z=x.view(n,64//size,size,640)
                    qstep=z.amax((2,3),keepdim=True).clamp_min(1.e-7)/127.
                    random=(z/qstep+torch.rand_like(z)).floor().clamp(0.,127.)
                    compare(f"sr{size}",(random*qstep).reshape_as(x))
                # Dither the component below one code; leave the accurate
                # part unchanged. Check fractional precision thresholds.
                ratio=x/t
                noise=torch.rand_like(x)
                for limit in (0.5,1.,2.):
                    y=torch.where(ratio<limit,(ratio+noise).floor(),ratio.round())
                    compare(f"low{limit}",y.clamp(0.,127.)*t)
                # The high precision mass is only a diagnostic. Unlike
                # the current matrix path it needs an independent reduction.
                a=((coded@vf)-nx).sum(0)
                b=(coded-x).sum((0,2))[:,None]
                for label,mu in (("center",value[256:8192].mean(0)),("none",0.)):
                    rec=metrics[f"fpmass_{label}_all"]
                    rec[0]+=((a-b*mu)/d).square().sum(dtype=torch.float64)
                    rec[1]+=norm
    return {k:v.tolist() for k,v in metrics.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,default=Path("/states/fast2/live-tensors"))
    parser.add_argument("--banks",type=int,default=8)
    parser.add_argument("--layers",type=int,nargs="+",default=list(range(48)))
    parser.add_argument("--file",type=Path,default=Path("axis.json"))
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(800)
    result={}
    for layer in args.layers:
        result[layer]=evaluate(args.input/f"tail-layer-{144+layer}.pt",args.banks)
        args.file.write_text(json.dumps(result,allow_nan=False))
        print("PV_AXIS",layer)
