"""Out-of-domain PV risk and proxies on complete, real K640 physical row banks.

CPU only. Separate four stress prompts from downstream testing. A bank's FP
reference is the same INT8 QK, FP16 LUT, wide accumulator and FP16 PV path.
The change in the numerator and in the denominator are evaluated together.
Repaired rows keep their fallback output. They do not inflate error ratios.
"""
import argparse
from pathlib import Path
import json
import math

import torch
from pv_rounding import fast_weights

COUNTS = (1,2,3,4,6,8,12,16,20,24)


def one(frame,groups=16,seed=0):
    q,k,v,qs,ks=(frame[name].cpu() for name in ("q","k","v","qs","ks"))
    q=q.reshape(-1,128).float()
    qs=qs.flatten()
    ctx=k.size(1)
    assert ctx in (24576,32768) and ks.shape==(4,ctx)
    old=(ctx-8192)//640-1
    assert old>=max(COUNTS)
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    physical=layout[torch.argsort(frame["inverse"].flatten().long())].view(-1,64)
    anchors=frame["center"].reshape(4096,-1).float()
    assert (anchors==anchors[:,0:1]).all()
    guarded=torch.zeros((32,64),dtype=torch.bool)
    for w,tiles in frame["repair_plan"]:
        for h,t in tiles:
            guarded[h,w//128+t]=True
    col=torch.arange(ctx)[None,:]
    result=[]
    for h in range(4):
        v0=v[h].half().float()
        peak=float(v0[256:8192].abs().max())
        g=max(1,min(127,math.floor(112./max(1.e-5,peak))))
        val=(v0*g).round().clamp(-128,127)/g
        kc=k[h].float().T.contiguous()
        gain=float(frame["factors"][h])
        score=torch.zeros((len(COUNTS),5),dtype=torch.float64)
        samples=energy=0.
        win_heads=set()
        smax=[]
        for b in range(groups):
            # Cover every causal sub-window and all physical banks.
            w=(b*7+3*h+seed)%16
            j=(b*3+h*7+b//8+seed)%8
            z=(b*5+2*h+b//16+seed)%8
            bank=(w*32+h*8+j)*8+z
            ids=physical[bank]
            assert (ids//65536==h).all()
            win_heads.add(bank)
            live=~guarded[ids//8192,ids%8192//128]
            if not live.any():
                continue
            end=ctx-8192+w*512
            raw=q[ids]@kc
            x=fast_weights(raw,qs[ids,None],ks[h,None,:],anchors[bank,0],
                           col>=end,math.log(gain),col<=ctx-8192+ids[:,None]%8192)
            x[:,end:]*=gain
            x[~live]=0.
            d=x.sum(1,keepdim=True)
            d[~live]=1.
            assert torch.isfinite(x).all() and d.min()>0
            y=(x@v0)/d
            samples+=int(live.sum())
            energy+=float(y.square().sum(dtype=torch.float64))
            smax.append(float(anchors[bank,0]))
            n=max(COUNTS)
            seg=slice(640,(n+1)*640)
            p=x[:,seg].view(64,n,640).transpose(0,1).contiguous()
            m=127./p.amax((1,2),keepdim=True).clamp_min(1e-7)
            b8=(p*m).round().clamp(0.,127.)/m
            vv=val[seg].view(n,640,128)
            norm=p@v0[seg].view_as(vv)
            da=(b8@vv-norm).cumsum(0)
            db=(b8-p).sum(-1,keepdim=True).cumsum(0)
            mass=p.sum(-1,keepdim=True).cumsum(0)
            vnorm=norm.cumsum(0)
            for slot,c in enumerate(COUNTS):
                dx,dd=da[c-1],db[c-1]
                residual=dx-dd*y
                diff=residual/(d+dd).clamp_min(1.e-15)
                # For a scalar post-weight multiplier near 1, linearize
                # y(a)=(N+dx+(a-1)*Ncode)/(D+dd+(a-1)*Dcode).
                tangent=(vnorm[c-1]+dx-(mass[c-1]+dd)*(y+diff))/(d+dd).clamp_min(1.e-15)
                score[slot,0]+=diff.square().sum(dtype=torch.float64)
                score[slot,1]+=(diff*tangent).sum(dtype=torch.float64)
                score[slot,2]+=tangent.square().sum(dtype=torch.float64)
                score[slot,3]+=(mass[c-1]/d).sum()
                score[slot,4]+=(dd/d).sum()
        assert len(win_heads)==groups
        kvrows=slice(h*65536,(h+1)*65536)
        result.append(dict(kv=h,v_gain=g,v_peak=peak,k_peak=float(ks[h,256:8192].max()),
                         qs_mean=float(qs[kvrows].mean()),center_avg=sum(smax)/max(1,len(smax)),
                         samples=int(samples),energy=energy,budgets=score.tolist()))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",nargs="+",type=Path,required=True)
    p.add_argument("--indices",type=int,nargs="+",default=range(96,192))
    p.add_argument("--banks",type=int,default=16)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    result=dict(counts=COUNTS,banks=a.banks,seed=a.seed,rows={})
    for root in a.inputs:
        name=root.name
        assert name not in result["rows"]
        result["rows"][name]={}
        for idx in a.indices[a.rank::a.workers]:
            state=torch.load(root/f"tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
            result["rows"][name][idx]=one(state,a.banks,a.seed)
            tmp=a.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(a.out)
            print("DOMAIN_RISK",name,idx,flush=True)
