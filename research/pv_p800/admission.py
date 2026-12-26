"""Is a bank-local EW maximum useful for admitting an INT8 PV?

This diagnostic uses the actual K640 64x640 banks. It never looks at an
answer or a scored prompt. A second plane of V may cost extra on device.
The oracle knows the exact row normalizer and is not deployable. All modes
use the same fallback mask as the capture to isolate quantizer differences.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from pv_rounding import fast_weights

LIMITS = [0.]+[2.**i for i in range(-26,0)]+[1.,4.,65504.]


def pick(frame, groups, seed, oracle=False):
    q,k,v,qs,ks=(frame[name].cpu() for name in ("q","k","v","qs","ks"))
    q=q.reshape(-1,128).float()
    qs=qs.flatten()
    ctx=k.size(1)
    assert ctx in (24576,32768) and ks.shape==(4,ctx)
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    physical=layout[torch.argsort(frame["inverse"].flatten().long())].view(-1,64)
    anchors=frame["center"].reshape(4096,-1).float()
    assert (anchors==anchors[:,:1]).all()
    guarded=torch.zeros((32,64),dtype=torch.bool)
    for w,tiles in frame["repair_plan"]:
        for h,t in tiles:
            guarded[h,w//128+t]=True
    col=torch.arange(ctx)[None,:]
    result=[]
    limits=torch.tensor(LIMITS)
    for h in range(4):
        v0=v[h].half().float()
        peak=float(v0[256:8192].abs().max())
        g=max(1,min(127,math.floor(112./max(1.e-5,peak))))
        val=(v0*g).round().clamp(-128,127)/g
        kc=k[h].float().T.contiguous()
        lift=float(frame["factors"][h])
        score={}
        energy=0.
        samples=pairs=panels=0
        for b in range(groups):
            w=(b*7+3*h+seed)%16
            j=(b*3+h*7+b//8+seed)%8
            z=(b*5+2*h+b//16+seed)%8
            bank=(w*32+h*8+j)*8+z
            ids=physical[bank]
            assert (ids//65536==h).all()
            live=~guarded[ids//8192,ids%8192//128]
            end=ctx-8192+w*512
            raw=q[ids]@kc
            x=fast_weights(raw,qs[ids,None],ks[h,None,:],anchors[bank,0],
                           col>=end,math.log(lift),col<=ctx-8192+ids[:,None]%8192)
            x[:,end:]*=lift
            d=x.sum(1,keepdim=True)
            if not live.any():
                continue
            # Capture the bank peak BEFORE the fallback overwrites selected
            # rows. Repaired queries can otherwise make a panel look safer.
            n=end//640-1
            seg=slice(640,(n+1)*640)
            hi=x[:,seg].reshape(64,n,640).amax((0,2))
            if not torch.isfinite(hi).all():
                hi=torch.nan_to_num(hi,nan=65504.,posinf=65504.)
            d[~live]=1.
            x[~live]=0.
            assert torch.isfinite(x).all() and d.min()>0
            y=(x@v0)/d
            samples+=int(live.sum())
            energy+=float(y.square().sum(dtype=torch.float64))
            pairs+=int((ctx-8192+ids[live]%8192+1).sum())
            panels+=n
            p=x[:,seg].view(64,n,640).transpose(0,1).contiguous()
            m=127./hi[:,None,None].clamp_min(1e-7)
            b8=(p*m).round().clamp(0.,127.)/m
            vv=val[seg].view(n,640,128)
            dn=b8@vv-p@v0[seg].view_as(vv)
            dm=(b8-p).sum(-1,keepdim=True)
            risk={"peak":hi, "elide":hi, "prefix":torch.arange(n).float()+1}
            contribution=p@v0[seg].view_as(vv)
            flow=p.sum(-1,keepdim=True)
            if oracle:
                risk["normalized"]=(p/d).amax((1,2))
                risk["exact"]=((dn-dm*y)/d).square().sum((1,2)).sqrt()
            for name,level in risk.items():
                threshold=limits if name!="prefix" else torch.tensor([0,1,2,3,4,6,8,10,12,14,16,20,24,64])
                order=torch.argsort(level)
                cut=torch.searchsorted(level[order],threshold,right=True)
                def collect(delta):
                    bins=delta[order].cumsum(0)
                    return torch.cat([torch.zeros_like(bins[:1]),bins],0)[cut]
                de=collect(-flow if name=="elide" else dm)
                diff=(collect(-contribution if name=="elide" else dn)-de*y)/(d+de).clamp_min(1.e-15)
                error=diff.square().sum((1,2),dtype=torch.float64)
                data=torch.stack((error,cut.double(),cut.double()*live.sum()*640),dim=1)
                if name not in score:
                    score[name]=torch.zeros_like(data)
                score[name]+=data
        result.append(dict(kv=h,energy=energy,samples=samples,pairs=pairs,panels=panels,
                           values={k:t.tolist() for k,t in score.items()}))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--groups",type=int,default=16)
    p.add_argument("--seed",type=int,default=3)
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--oracle",action="store_true")
    p.add_argument("--layers",type=int,nargs="+",default=range(96,192))
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    data=dict(limits=LIMITS,groups=a.groups,seed=a.seed,source=a.input.name,rows={})
    for idx in a.layers[a.rank::a.workers]:
        state=torch.load(a.input/f"tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
        data["rows"][idx]=pick(state,a.groups,a.seed,a.oracle)
        tmp=a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,allow_nan=False))
        tmp.replace(a.output)
        print("ADMISSION",idx,flush=True)


if __name__=="__main__":
    main()
