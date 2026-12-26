"""Numerical-only test of moving key salience from the P codes to V codes.

Uses held-fixed complete P banks from real K640 replays. It is not a kernel
latency result. A key gain S moves as P/S, V*S, 1*S including the denominator.
No score from a future query is needed for the two deployable priors. The
bank-informed prior and the U8 and stochastic encoders are cost-free oracles.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from pv_rounding import fast_weights


N=(4,8,16,24)
LIMIT=(max(N)+1)*640


def priors(q,qs,k,ks,h):
    # Only the first new token in this chunk. All tested keys are history,
    # and all queries can already see the first token.
    first=q[h*8:h*8+8,0].float()
    sample=first @ k[h,640:LIMIT].float().T
    sample=sample*qs.reshape(32,-1)[h*8:h*8+8,:1]*ks[h].flatten()[None,640:LIMIT]
    sample=sample.view(8,max(N),640)
    norm=(k[h,640:LIMIT].float().norm(dim=1)*ks[h].flatten()[640:LIMIT]).view(max(N),640)
    def positive(t):
        z=(t-t.mean(1,keepdim=True))/t.std(1,keepdim=True).clamp_min(1.e-6)
        return torch.exp((z-1.5).clamp(-4.,0.)*.5)
    return dict(first=positive(torch.logsumexp(sample,dim=0)),
                norm=positive(norm),first_peak=positive(sample.amax(dim=0)))


def sampled_banks(frame,idx,banks,*,key_priors=True,integer_dots=False,whole_history=False):
    q,k,v,qs,ks=(frame[x].cpu() for x in ("q","k","v","qs","ks"))
    assert k.dtype==q.dtype==torch.int8
    ctx=k.shape[1]
    assert ctx==(idx//48+1)*8192
    assert not (key_priors and whole_history)
    upper=(ctx-8192)//640*640 if whole_history else LIMIT
    anchors=frame["center"].reshape(-1,64)
    assert torch.equal(anchors,anchors[:,:1].expand_as(anchors))
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    physical=layout[frame["inverse"].flatten().long().argsort()].view(-1,64)
    repaired=torch.zeros(32,64,dtype=torch.bool)
    for start,tiles in frame["repair_plan"]:
        for head,t in tiles:
            repaired[head,start//128+t]=True
    col=torch.arange(ctx)[None,:]
    for h in range(4):
        vv=v[h].half().float()
        vg=max(1,min(127,math.floor(112./max(1.e-5,float(vv[256:8192].abs().amax())))))
        gain=float(frame["factors"][h])
        operand=k[h].T if integer_dots else k[h].float().T.contiguous()
        targets=vv[640:upper].reshape(-1,640,128)
        def move(raw):
            mass=(raw*vg).round().clamp(1.,vg)
            return mass,(targets*mass[:,:,None]).round().clamp(-128,127)
        extra=priors(q,qs,k,ks,h) if key_priors else {}
        extra["normal"]=targets.new_ones(targets.shape[:2])
        stored={name:move(value) for name,value in extra.items()}
        for b in range(banks):
            w=(b*5+h*3+idx)%16
            loc=((w*4+h)*64+(b*19+idx*3+h)%64)
            pos=physical[loc]
            assert (pos//65536==h).all()
            keep=~repaired[pos//8192,pos%8192//128]
            if not keep.any():
                continue
            tail=ctx-8192+w*512
            rows_q=q.reshape(-1,128)[pos]
            if integer_dots:
                raw=torch._int_mm(rows_q.contiguous(),operand)
                assert raw.dtype==torch.int32
                dot=raw.float()
            else:
                dot=rows_q.float()@operand
            p=fast_weights(dot,qs.flatten()[pos,None],ks[h][None,:],anchors[loc,0],
                           col>=tail,math.log(gain),col<=ctx-8192+pos[:,None]%8192)
            p[:,tail:]*=gain
            assert torch.isfinite(p[keep]).all() and (p[keep].sum(1)>0).all()
            x=p[:,640:upper].reshape(64,-1,640).transpose(0,1).contiguous()
            rows_p=x[:,keep]
            d=p[keep].sum(1,keepdim=True)
            y=(p[keep]@vv)/d
            real=rows_p@targets
            rmass=rows_p.sum(2,keepdim=True)
            item=p,x,keep,d,y,vg,real,rmass,stored,move
            yield (h,item) if whole_history else item


def evaluate(frame,idx,banks):
    loss={}
    energy=0.
    rows=0
    for p,x,keep,d,y,vg,real,rmass,stored,move in sampled_banks(frame,idx,banks):
        rows+=int(keep.sum())
        energy+=y.square().sum(dtype=torch.float64).item()
        def experiment(tag,entry,codes=127.,dither=False):
            s,values=entry
            xp=x*(vg/s[:,None,:])
            scale=codes/xp.amax((1,2),keepdim=True).clamp_min(1.e-7)
            units=xp[:,keep]*scale
            if dither:
                u=(units+torch.rand_like(units)).floor()
            else:
                u=units.round()
            u=u.clamp(0.,codes)
            denom=(u@s[:,:,None])/(scale*vg)
            num=(u@values)/(scale*vg)
            dn=(num-real).cumsum(0)
            dm=(denom-rmass).cumsum(0)
            point=loss.setdefault(tag,torch.zeros(len(N),dtype=torch.float64))
            for j,n in enumerate(N):
                difference=(dn[n-1]-y*dm[n-1])/(d+dm[n-1]).clamp_min(1.e-30)
                point[j]+=difference.square().sum(dtype=torch.float64)
        for tag,entry in stored.items():
            experiment(tag,entry)
        experiment("u8_oracle",stored["normal"],255.)
        experiment("dither_oracle",stored["normal"],127.,True)
        # These variants require the complete P for this very bank
        # before V could be chosen, breaking cross-bank V sharing.
        peak=x.amax(1)
        ratio=(peak/peak.amax(1,keepdim=True).clamp_min(1.e-7)).clamp(0.,1.)
        experiment("bank_oracle",move(ratio.sqrt().clamp_min(.0625)))
        experiment("bank_oracle_low",move(ratio.clamp_min(.0625)))
    assert rows>0 and energy>0
    return {"rows":rows,"energy":energy,"loss":{tag:y.tolist() for tag,y in loss.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--banks",type=int,default=12)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--layers",nargs="+",type=int,default=list(range(96,192)))
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    data=dict(banks=a.banks,counts=N,rows={})
    for i in a.layers:
        torch.manual_seed(700+i)
        frame=torch.load(a.input/f"tail-layer-{i}.pt",map_location="cpu",weights_only=True)
        data["rows"][i]=evaluate(frame,i,a.banks)
        a.out.write_text(json.dumps(data,allow_nan=False))
        print("KEY_COMPENSATION",i,flush=True)
