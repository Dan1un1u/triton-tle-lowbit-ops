"""Precision-selection cost vs. a shared V operand for real K640 task pairs.

Separate exact minima of erased softmax mass from output errors for specific
selection heuristics. No hardware speeds, no assumed cost-free production
access to dense P. Each group is constrained to use INT8 on exactly k of
the same 24 complete non-initial panels, regardless of the number of rows.
"""
from argparse import ArgumentParser
from pathlib import Path
import math
import json
import torch

from pv_rounding import fast_weights

K=(2,4,8,12,16,24)
G=(1,2,4,8,16)
T=640


def best(cost,g,k,continuous):
    assert cost.shape==(16,24) and 16%g==0 and 0<k<=24
    pooled=cost.view(-1,g,24).sum(1)
    if continuous:
        left=pooled.unfold(1,k,1).sum(2).argmin(1)
        idx=left[:,None]+torch.arange(k)
    else:
        idx=pooled.argsort(dim=1,stable=True)[:,:k]
    mask=torch.zeros_like(pooled,dtype=torch.bool).scatter_(1,idx,True)
    return mask.repeat_interleave(g,dim=0)


def panel_rows(state,idx,h,region,*,operands=False):
    q,k,v,qs,ks=(state[x] for x in ("q","k","v","qs","ks"))
    assert q.dtype==k.dtype==torch.int8
    context=k.shape[1]
    assert context==(1+idx//48)*8192 and context in (24576,32768)
    # The first 14 windows are paired by the 224-CTA schedule.
    win=(region*5+idx*3+h)%14
    pair=(region+idx+h)%4
    loc=((win*4+h)*4+pair)*16
    positions=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    rows=positions[torch.argsort(state["inverse"].flatten().long())].view(-1,64)[loc:loc+16]
    anchor=state["center"].view(-1,64)[loc:loc+16]
    assert torch.equal(anchor,anchor[:,:1].expand_as(anchor))
    assert (rows//65536==h).all() and (rows%8192//512==win).all()
    bad=torch.zeros(32,64,dtype=torch.bool)
    for start,tiles in state["repair_plan"]:
        for head,tile in tiles:
            bad[head,start//128+tile]=True
    cols=torch.arange(context)[None,:]
    origin=context-8192+win*512
    tail=float(state["factors"][h])
    vv=v[h].half().float()
    gv=max(1,min(127,math.floor(112./max(1.e-5,float(vv[256:8192].abs().amax())))))
    value=vv[T:T*25].view(24,T,128)
    vc=(value*gv).round().clamp_(-128.,127.).to(torch.int8)
    saved=[]
    for bank,pos in enumerate(rows):
        valid=~bad[pos//8192,pos%8192//128]
        dot=torch._int_mm(q.reshape(-1,128)[pos],k[h].T)
        assert dot.dtype==torch.int32
        p=fast_weights(dot.float(),qs.flatten()[pos,None],ks[h,None,:],anchor[bank,0],cols>=origin,
                       math.log(tail),cols<=context-8192+pos[:,None]%8192)
        p[:,origin:]*=tail
        assert torch.isfinite(p).all() and (p[valid].sum(1)>0).all()
        x=p[:,T:25*T].reshape(64,24,T).transpose(0,1)
        if operands:
            d=p.sum(1,keepdim=True)
            d[~valid]=1.
            y=(p@vv)/d
            y[~valid]=0.
            saved.append((x.contiguous(),valid,d,y))
            continue
        peak=x.amax((1,2))
        mul=127./peak.clamp_min(1.e-7)
        code=(x*mul[:,None,None]).round().clamp_(0,127).to(torch.int8).contiguous()
        d=p.sum(1,keepdim=True)
        d[~valid]=1.
        y=(p@vv)/d
        y[~valid]=0.
        prod=torch.stack([torch._int_mm(a,b) for a,b in zip(code,vc)])
        assert prod.dtype==torch.int32
        dn=prod.float()/(mul[:,None,None]*gv)-x@value
        dm=code.float().sum(2,keepdim=True)/mul[:,None,None]-x.sum(2,keepdim=True)
        dn[:,~valid]=0.
        dm[:,~valid]=0.
        # First-order numerator of exact normalized output error.
        de=(dn-y*dm)/d
        dd=dm/d
        missing=((x*(code==0)).sum(2,keepdim=True)/d)[:,valid].double().sum((1,2))
        visible=(x.sum(2,keepdim=True)/d)[:,valid].double().sum((1,2))
        saved.append((de.contiguous(),dd.contiguous(),y,missing,visible,peak,valid))
    if operands:
        return saved,value,vc,gv
    return [torch.stack(t)for t in zip(*saved)]


def screen(state,idx,groups):
    # Retain the complete error vector for each panel. Products of panel
    # errors are included when forming L2 for selected sets.
    schemes=["prefix"]+[f"{f}-{g}" for g in G for f in ("mass","contiguous","diagonal","peak")]
    lost=torch.zeros(len(schemes),len(K),dtype=torch.double)
    energy=0.
    err=torch.zeros_like(lost)
    mass=0.
    rows=0
    switches=torch.zeros_like(lost)
    for h in range(4):
        for region in range(groups):
            de,dd,y,missing,visible,peak,valid=panel_rows(state,idx,h,region)
            rows+=int(valid.sum())
            mass+=float(visible.sum())
            energy+=float(y.square().sum(dtype=torch.float64))
            # The squared first-order term is a selection heuristic. The
            # reported L2 below includes changed denominators, not a Taylor
            # estimate or a sum of independent single-panel errors.
            diag=de.square().sum((2,3),dtype=torch.double)
            spec=[]
            for n in K:
                choices=[(torch.arange(24)<n).expand(16,-1)]
                for g in G:
                    choices.extend([best(missing,g,n,False),best(missing,g,n,True),
                                    best(diag,g,n,False),best(peak.double(),g,n,False)])
                spec.append(torch.stack(choices))
            mask=torch.stack(spec,1).float()
            switches+=(mask[:,:,:,1:]!=mask[:,:,:,:-1]).double().mean(2).sum(2)
            cur=(mask*missing).sum((2,3))
            for j in range(1,len(schemes),4):
                assert (cur[j]<=cur[j+1: j+4]+1.e-10).all()
                assert (cur[j+1]<=cur[0]+1.e-10).all()
                if j>1:
                    assert (cur[j-4:j-2]<=cur[j:j+2]+1.e-10).all()
            lost+=cur
            flat=mask.flatten(0,1).transpose(0,1).contiguous()
            num=(flat@de.view(16,24,-1)).view(16,-1,64,128)
            den=1.+flat@dd.view(16,24,64)
            assert torch.isfinite(den).all() and (den>0.).all()
            err+=(num/den[:,:,:,None]).square().sum((0,2,3),dtype=torch.double).reshape_as(err)
    assert torch.equal(err[:,-1],err[0,-1].expand(len(schemes)))
    return dict(rows=rows,energy=energy,mass=mass,
                estimates={t:dict(loss=e.tolist(),erased=l.tolist(),transitions=r.tolist())
                           for t,e,l,r in zip(schemes,err,lost,switches)})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--groups",type=int,default=1)
    p.add_argument("--layers",type=int,nargs="+",default=list(range(96,192)))
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    assert 1<=a.groups<=14 and not a.out.exists()
    torch.set_num_threads(a.threads)
    data=dict(groups=a.groups,k=K,g=G,rows={})
    for i in a.layers:
        frame=torch.load(a.input/f"tail-layer-{i}.pt",map_location="cpu",weights_only=True)
        z=screen(frame,i,a.groups)
        data["rows"][i]=z
        a.out.write_text(json.dumps(data,allow_nan=False))
        print("PANEL_CHOICE",i,z["rows"],z["energy"],z["mass"],flush=True)
