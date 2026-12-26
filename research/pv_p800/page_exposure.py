"""Can changing the composition of historical K640 panels buy more INT8 PV?

This is an offline, deliberately optimistic *numerical* screen. No timings,
no scored prompts and no change to the production cache. Keep the frozen
bank membership and same denominator codes. Permute the same 120 full
historical 128-token pages, applying identical permutations to K and V.
Compare causally available priors against controls that know the actual P.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from pv_rounding import fast_weights

COUNTS=(4,8,16,24)
TILE=640
PAGE=128
LENGTH=max(COUNTS)*TILE
STOP=LENGTH+TILE
MODES=("original","k_norm_page","q0_page","q0_token","bank_page","bank_token")


def order_by(score,width):
    # Move all keys of a page together, preserve positions inside each page.
    n=score.numel()
    assert n%width==0 and torch.isfinite(score).all()
    values=score.reshape(-1,width).amax(1)
    idx=values.argsort(stable=True)
    perm=(width*idx[:,None]+torch.arange(width)).flatten()
    assert torch.equal(perm.sort().values,torch.arange(n))
    return perm


def scores(q,k,qs,ks,group):
    k=k[group,TILE:STOP].contiguous()
    assert q.dtype==k.dtype==torch.int8
    steps=ks[group].flatten()[TILE:STOP]
    k_norm=k.float().norm(dim=1)*steps
    # The first *new* query across the eight users of this KV head only.
    # No later query and no future key participates in either prior.
    qs0=qs.reshape(32,-1)[group*8:group*8+8,:1]
    codes=q[group*8:group*8+8,0].contiguous()
    dot=torch._int_mm(codes,k.T)
    assert dot.dtype==torch.int32
    logits=dot.float()*qs0*steps[None,:]
    heat=torch.softmax(logits,dim=1).amax(0)
    return dict(original=torch.arange(LENGTH),k_norm_page=order_by(k_norm,PAGE),
                q0_page=order_by(heat,PAGE),q0_token=order_by(heat,1))


def increments(x,values,vg,keep,perm,original=None):
    panel=x[:,perm].view(64,-1,TILE).transpose(0,1).contiguous()
    count=panel.size(0)
    value=values[perm].view(count,TILE,128)
    step=127./panel.amax((1,2)).clamp_min(1.e-7)
    assert torch.isfinite(step).all()
    # Same FP16 EW weights, same RNE and V scale as the K640 schedule.
    code=(panel*step[:,None,None]).round().clamp_(0.,127.).to(torch.int8)
    packed=(value*vg).round().clamp_(-128.,127.).to(torch.int8)
    product=torch.stack([torch._int_mm(a,b) for a,b in zip(code,packed)])
    assert product.dtype==torch.int32
    restored=product.float()/(step[:,None,None]*vg)
    mass=code.int().sum(2,keepdim=True).float()/step[:,None,None]
    real=panel@value
    denom=panel.sum(2,keepdim=True)
    # A permutation may only reassign weights, not change their float PV.
    check=(real[:,keep].double().sum(0),denom[:,keep].double().sum(0))
    if original is not None:
        for a,b in zip(check,original):
            assert (a-b).norm() <= 2e-5*b.norm()+1.e-13
    err=torch.cat((restored-real,mass-denom),2)[:,keep]
    return err.cumsum(0),check


def evaluate(f,idx,banks,modes,*,historical=None,counts=COUNTS,by_head=False):
    q,k,v,qs,ks=(f[x].cpu() for x in ("q","k","v","qs","ks"))
    ctx=k.shape[1]
    assert q.shape==(32,8192,128) and ctx==8192*(1+idx//48) and ctx-8192>=STOP
    shift=f["center"].view(-1,64)
    assert torch.equal(shift,shift[:,:1].expand_as(shift))
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    physical=layout[f["inverse"].flatten().long().argsort()].view(-1,64)
    repaired=torch.zeros(32,64,dtype=torch.bool)
    for start,tiles in f["repair_plan"]:
        for head,t in tiles:
            repaired[head,start//128+t]=True
    col=torch.arange(ctx)[None,:]
    losses={mode:torch.zeros(len(counts),dtype=torch.float64) for mode in modes}
    breakdown=[]
    energy=0.
    rows=0
    for h in range(4):
        vv=v[h].half().float()
        vg=max(1,min(127,math.floor(112./max(1.e-5,float(vv[256:8192].abs().amax())))))
        gain=float(f["factors"][h])
        perms=scores(q,k,qs,ks,h)
        if historical is not None:
            perms.update(historical(h))
        if by_head:
            checkpoint=energy,rows,{key:val.clone()for key,val in losses.items()}
        for b in range(banks):
            w=(b*5+h*3+idx)%16
            loc=((w*4+h)*64+(b*19+idx*3+h)%64)
            pos=physical[loc]
            assert (pos//65536==h).all()
            keep=~repaired[pos//8192,pos%8192//128]
            if not keep.any():
                continue
            tail=ctx-8192+w*512
            raw=torch._int_mm(q.reshape(-1,128)[pos],k[h].T)
            assert raw.dtype==torch.int32
            p=fast_weights(raw.float(),qs.flatten()[pos,None],ks[h][None,:],shift[loc,0],
                           col>=tail,math.log(gain),col<=ctx-8192+pos[:,None]%8192)
            p[:,tail:]*=gain
            assert torch.isfinite(p).all()
            d=p[keep].sum(1,keepdim=True)
            y=(p[keep]@vv)/d
            energy+=y.square().sum(dtype=torch.float64).item()
            rows+=int(keep.sum())
            x=p[:,TILE:STOP]
            # These two post-hoc controls are NOT deployment proposals.
            # Each group would want a different permutation of the same V.
            heat=x.amax(0)
            perms.update(bank_page=order_by(heat,PAGE),bank_token=order_by(heat,1))
            check=None
            for mode in modes:
                cumulative,total=increments(x,vv[TILE:STOP],vg,keep,perms[mode],check)
                if check is None:
                    check=total
                z=cumulative[[n-1 for n in counts]]
                dm=z[:,:,128:]
                assert ((d+dm)>0).all()
                err=(z[:,:,:128]-y*dm)/(d+dm)
                losses[mode]+=err.square().sum((1,2),dtype=torch.float64)
        if by_head:
            baseline,total,old=checkpoint
            breakdown.append(dict(energy=energy-baseline,rows=rows-total,
                error={k:(v-old[k]).tolist()for k,v in losses.items()}))
    result=dict(energy=energy,rows=rows,error={k:v.tolist() for k,v in losses.items()})
    if by_head:
        result["heads"]=breakdown
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--banks",type=int,default=12)
    ap.add_argument("--layers",type=int,nargs="+",default=list(range(96,192)))
    ap.add_argument("--modes",choices=MODES,nargs="+",default=MODES)
    args=ap.parse_args()
    assert 1<=args.banks<=16 and args.modes[0]=="original" and not args.out.exists()
    torch.set_num_threads(args.threads)
    result=dict(banks=args.banks,counts=COUNTS,modes=args.modes,rows={})
    for idx in args.layers:
        state=torch.load(args.input/f"tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
        row=evaluate(state,idx,args.banks,args.modes)
        result["rows"][idx]=row
        args.out.write_text(json.dumps(result,allow_nan=False))
        print(idx,row["rows"],row["energy"],[round(math.sqrt(v[-1]/row["energy"]),6)
                                              for v in row["error"].values()],flush=True)
