"""Explore the statistical cost of sharing P across queries on held-out calibration only.

Preserve all original rows and the actual scalar exponent anchors. To isolate the
P quantizer, re-center exact copies of P by a per-bank offset in log space before
changing the row order. This screen ignores the extra noise and fallback due to
a new LUT anchor. It is NOT a hardware timing, nor the PyTorch acceptance test.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
import torch
from pv_rounding import fast_weights


def estimate(state, layer, regions):
    q,k,v,qs,ks=(state[key] for key in ("q","k","v","qs","ks"))
    assert q.dtype==k.dtype==torch.int8 and k.shape==(4,32768,128)
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    order=layout[torch.argsort(state["inverse"].flatten().long())].view(-1,512)
    centers=state["center"].view(-1,512)
    flags=torch.zeros((32,64),dtype=torch.bool)
    for window,tiles in state["repair_plan"]:
        for h,t in tiles:
            flags[h,window//128+t]=True
    stats=defaultdict(lambda:[0.,0.,0.,0.])
    cols=torch.arange(32768)[None,:]
    sample=torch.cat((torch.arange(64),64+torch.arange(128)*(24576-65)//127))
    budgets=[2,4,8,12,24]
    limit=budgets[-1]
    for head in range(4):
        value=v[head].half().float()
        gain=max(1,min(127,math.floor(112/max(1.e-5,float(value[256:8192].abs().max())))))
        val=value[640:640*(limit+1)].view(limit,640,128)
        vint=(val*gain).round().clamp(-128,127)/gain
        keys=k[head].float()
        for b in range(regions):
            pos=(5*b+7*head+layer)%16
            sub=(3*b+head+2*layer)%8
            j=pos*32+8*head+sub
            idx=order[j]
            assert (idx//65536==head).all()
            keep=~flags[idx//8192,idx%8192//128]
            if not keep.any():
                continue
            causal=idx%8192+24576
            end=24576+pos*512
            dot=q.reshape(-1,128)[idx].float()@keys.T
            s=qs.flatten()[idx,None]
            g=float(state["factors"][head])
            ctr=centers[j].float()
            p=fast_weights(dot,s,ks[head,None,:],ctr[:,None],cols>=end,math.log(g),cols<=causal[:,None])
            p[:,end:]*=g
            p[~keep]=0.
            d=p.sum(1,keepdim=True)
            d[~keep]=1.
            assert torch.isfinite(p).all() and d.min()>0
            num=p@value
            base=num/d
            norm=float(base.square().sum(dtype=torch.float64))
            x=p[:,640:640*(limit+1)].view(512,limit,640).transpose(0,1).contiguous()
            survey=dot[:,sample]*s*ks[head,sample][None,:]
            typical=survey[:,65:].mean(-1)
            sd=survey[:,65:].std(-1)
            groups={"production":torch.arange(512),"same_head":idx.argsort(),
                    "mean":typical.argsort(),"mean_sigma":(typical+sd*2.8).argsort(),
                    "peak":survey.amax(-1).argsort(),"history_peak":survey[:,65:].amax(-1).argsort(),
                    "log_mass":survey[:,65:].logsumexp(-1).argsort(),
                    "head_interleave":((idx//8192)*1000+typical+sd*2.8).argsort()}
            y=x@val
            for name,perm in groups.items():
                # Divide by the exponent maximum of the 64 new rows, using the
                # restored pre-anchor magnitudes. No cross-region permutation.
                maxlog=x.amax(-1).log()+ctr[None,:]
                shared=maxlog.index_select(1,perm).view(limit,8,64).amax(-1,keepdim=True)
                peak=shared.expand(-1,-1,64).reshape(limit,512)[:,perm.argsort()]
                sc=(peak-ctr[None,:]).exp().unsqueeze(-1).clamp_min(1.e-18)/127.
                for c in ([1.,1.5] if name in ("production","same_head","mean_sigma") else [1.]):
                    scale=sc/c
                    code=(x/scale).round().clamp(0.,127.)
                    restored=code*scale
                    dn=(restored@vint-y).cumsum(0)
                    dd=(restored-x).sum(-1,keepdim=True).cumsum(0)
                    for count in budgets:
                        result=(num+dn[count-1])/(d+dd[count-1]).clamp_min(1.e-16)
                        score=stats[f"{name}_{c:g}_{count}"]
                        score[0]+=float((result-base).square().sum(dtype=torch.float64))
                        score[1]+=norm
                        score[2]+=float((dd[count-1]/d).square().sum(dtype=torch.float64))
                        score[3]+=int(keep.sum())
    return dict(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("/states/fast2/live-tensors"))
    p.add_argument("--regions",type=int,default=2)
    p.add_argument("--out",type=Path,default=Path("policy.json"))
    p.add_argument("--layers",type=int,nargs="+",default=list(range(48)))
    args=p.parse_args()
    torch.set_num_threads(4)
    answer={}
    for layer in args.layers:
        state=torch.load(args.input/f"tail-layer-{144+layer}.pt",map_location="cpu",weights_only=True)
        answer[layer]=estimate(state,layer,args.regions)
        print("BANK_ORDER",layer,{key:round(100*math.sqrt(a/b),3) for key,(a,b,c,d) in
                answer[layer].items() if key.endswith("_1_8")})
        args.out.write_text(json.dumps(answer,allow_nan=False))
