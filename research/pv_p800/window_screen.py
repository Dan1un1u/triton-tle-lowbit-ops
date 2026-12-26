"""Cost of choosing one uninterrupted S8 run per history, layer and KV group.

Calibration stays off the 384-task benchmark. Decode and future causal keys are
excluded from the search. Every panel carries its own physical EW peak.
"""
from pathlib import Path
import argparse
import json
import math

import torch
from pv_rounding import fast_weights


def choices(n):
    return [(start,length) for start in (1,3,5,9,13,17,21,25,29,33)
            for length in (2,3,4,6,8,10,12,16,20,24,28,32)
            if start+length<=n]


def sample(frame,idx,banks,*,observe=None,target=127,integer_dots=False,recovery=None):
    q,k,v,qs,ks=(frame[x].cpu() for x in ("q","k","v","qs","ks"))
    q=q.reshape(-1,128)
    if integer_dots:
        assert q.dtype==k.dtype==torch.int8
    else:
        q=q.float()
    qs=qs.flatten()
    ctx=k.size(1)
    assert ctx==8192*(1+idx//48)
    n=(ctx-8192)//640
    cuts=choices(n)
    first=torch.tensor([i-1 for i,j in cuts])
    stop=torch.tensor([i-1+j for i,j in cuts])
    last=n*640
    assert n in (25,38) and last<ctx-8192
    anchor=frame["center"].reshape(-1,64)
    assert torch.equal(anchor,anchor[:,:1].expand_as(anchor))
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    positions=layout[frame["inverse"].flatten().long().argsort()].view(-1,64)
    discard=torch.zeros((32,64),dtype=torch.bool)
    for w,tiles in frame["repair_plan"]:
        for h,t in tiles:
            discard[h,w//128+t]=True
    col=torch.arange(ctx)[None,:]
    risks=[]
    for h in range(4):
        g=float(frame["factors"][h])
        vv=v[h].half().float()
        vg=max(1,min(127,math.floor(112./max(1.e-5,float(vv[256:8192].abs().amax())))))
        values=vv[640:last].reshape(-1,640,128)
        code=(values*vg).round().clamp(-128.,127.)
        key=k[h].T if integer_dots else k[h].float().T.contiguous()
        count=0
        energy=0.
        loss=torch.zeros(len(cuts),dtype=torch.float64)
        picked=set()
        for b in range(banks):
            # Fixed seed-independent coverage. Training and validation are
            # distinct requests; all 16 causal windows appear at >=16 banks.
            w=(5*b+3*h+idx)%16
            bank=(w*4+h)*64+(17*b+3*(b//16)+2*h+idx)%64
            assert bank not in picked
            picked.add(bank)
            ids=positions[bank]
            assert (ids//65536==h).all()
            live=~discard[ids//8192,ids%8192//128]
            if not live.any(): continue
            start=ctx-8192+w*512
            logits=torch._int_mm(q[ids].contiguous(),key) if integer_dots else q[ids]@key
            assert not integer_dots or logits.dtype==torch.int32
            x=fast_weights(logits.float(),qs[ids,None],ks[h,None,:],anchor[bank,0],
                col>=start,math.log(g),col<=ctx-8192+ids[:,None]%8192)
            x[:,start:]*=g
            p=x[:,640:last].view(64,-1,640).transpose(0,1).contiguous()
            scale=target/p.amax((1,2),keepdim=True).clamp_min(1.e-7)
            if integer_dots:
                packed=(p*scale).round().clamp(0.,127.).to(torch.int8)
                mm=torch.stack([torch._int_mm(left,right) for left,right in zip(packed,code.to(torch.int8))])
                assert mm.dtype==torch.int32
                contractions=mm[:,live].float()
                pc=packed[:,live].float()
                p=p[:,live]
            else:
                p=p[:,live]
                pc=(p*scale).round().clamp(0.,127.)
                contractions=pc@code
            d=x[live].sum(1,keepdim=True)
            assert torch.isfinite(d).all() and d.min()>0.
            y=(x[live]@vv)/d
            energy+=float(y.square().sum(dtype=torch.float64))
            count+=len(y)
            dn=contractions/(scale*vg)-(p@values)
            dm=pc.sum(2,keepdim=True)/scale-p.sum(2,keepdim=True)
            if observe is not None:
                observe(h,d,y,dn,dm)
            if recovery is not None:
                assert integer_dots
                recovery(h, w, d, y, dn, dm, contractions/(scale*vg),
                         pc.sum(2,keepdim=True)/scale, first, stop)
            prefix=torch.cat((dn-dm*y,dm),dim=2).cumsum(0)
            z=torch.cat((torch.zeros_like(prefix[:1]),prefix),dim=0)
            diff=z.index_select(0,stop)-z.index_select(0,first)
            restored=d+diff[:,:,128:]
            # The unchanged first tile and causal block normally keep the
            # denominator positive. Exclude unsafe intervals if they do not.
            bad=(restored<=0).any((1,2))|~torch.isfinite(diff).all((1,2))
            cost=diff[:,:,:128].square().sum(-1)/(restored.squeeze(-1).clamp_min(1.e-16).square())
            loss+=cost.double().sum(1).masked_fill_(bad,1.e30)
        risks.append(dict(energy=energy,rows=count,loss=loss.tolist()))
    return risks


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--banks",type=int,default=24)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--p-target",type=int,choices=(127,192),default=127)
    p.add_argument("--integer-dots",action="store_true",help="Use INT32 CPU contractions for both QK and PV")
    args=p.parse_args()
    assert args.p_target==127 or args.integer_dots
    torch.set_num_threads(args.threads)
    result=dict(banks=args.banks,lengths={n:choices(n) for n in (25,38)},rows={})
    if args.integer_dots:
        result.update(target=args.p_target,integer_dots=True)
    for index in range(96,192):
        state=torch.load(args.input/f"tail-layer-{index}.pt",map_location="cpu",weights_only=True)
        result["rows"][index]=sample(state,index,args.banks,target=args.p_target,integer_dots=args.integer_dots)
        print("EXPOSURE_WINDOW",index,flush=True)
        if index%8==7:
            args.out.write_text(json.dumps(result,allow_nan=False))
