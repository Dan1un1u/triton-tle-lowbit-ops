"""Diagnostic row gains, using physical rows from P800 K640 captures.

The primary estimand is the best case in which the producer can scale
*all* unnormalised weights in a row for free. Dividing by the row sum then
cancels the factor. QK and PV both use real PyTorch signed INT8 -> INT32
dots. All scoring and table training are offline, not an XPU timing claim.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import time

TRAIN=("base","memo","program","stream","repeat","tables","logbook")
CHECK=("columns","bilingual","dialogue")
NAMES=("flat","offline","sample","factor","oracle","row")
T=640


def names(root):
    # The user may instead mount a canonical tree of 10 named subdirectories.
    return {d:(root/d if (root/d/"tail-layer-96.pt").is_file() else
             root/"order2/live-tensors" if d=="base" else
             root/("domains" if d in TRAIN[1:5] else "held11" if d in TRAIN else "newstress")/("calibrate-"+d))
            for d in TRAIN+CHECK}


def choices(n):
    return [(i,j) for i in (1,3,5,9,13,17,21,25,29,33)
            for j in (2,3,4,6,8,10,12,16,20,24,28,32) if i+j<=n]


def frame_data(state,idx,banks):
    """Match window_screen.sample exactly, including guards and physical order."""
    import torch
    from pv_rounding import fast_weights
    q,k,v,qs,ks=(state[x].cpu() for x in ("q","k","v","qs","ks"))
    assert q.dtype==k.dtype==torch.int8
    ctx=k.size(1)
    assert ctx==8192*(1+idx//48) and 96<=idx<192
    n=(ctx-8192)//T
    last=n*T
    anchor=state["center"].reshape(-1,64)
    assert torch.equal(anchor,anchor[:,:1].expand_as(anchor))
    order=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    rr=order[state["inverse"].flatten().long().argsort()].view(-1,64)
    bad=torch.zeros((32,64),dtype=torch.bool)
    for w,tiles in state["repair_plan"]:
        for h,t in tiles:
            bad[h,w//128+t]=True
    col=torch.arange(ctx)[None,:]
    step=(ctx-8192)//384*384
    ids=torch.cat((torch.arange(64),64+torch.arange(128)*(step-1-64)//127))
    for h in range(4):
        factor=float(state["factors"][h])
        vv=v[h].half().float()
        vg=max(1,min(127,math.floor(112./max(1.e-5,float(vv[256:8192].abs().amax())))))
        values=vv[T:last].reshape(-1,T,128)
        vc=(values*vg).round().clamp(-128.,127.).to(torch.int8)
        seen=set()
        for b in range(banks):
            w=(5*b+3*h+idx)%16
            bank=(w*4+h)*64+(17*b+3*(b//16)+2*h+idx)%64
            assert bank not in seen
            seen.add(bank)
            pos=rr[bank]
            assert (pos//65536==h).all() and (pos%8192//512==w).all()
            live=~bad[pos//8192,pos%8192//128]
            if not live.any():
                continue
            start=ctx-8192+w*512
            raw=torch._int_mm(q.reshape(-1,128)[pos].contiguous(),k[h].T)
            assert raw.dtype==torch.int32
            ctxmask=col>=start
            valid=col<=ctx-8192+pos[:,None]%8192
            u=qs.flatten()[pos,None]
            def weights(bias):
                p=fast_weights(raw.float(),u,ks[h,None,:],bias,ctxmask,math.log(factor),valid)
                p[:,start:]*=factor
                return p
            a=anchor[bank,0]
            p=weights(a)
            assert torch.isfinite(p).all() and (p.sum(1)[live]>0).all()
            # Preserve the exact 64-row grouping. A row later repaired
            # still contributes to the producer's scale maximum.
            x=p[:,T:last].view(64,-1,T).transpose(0,1).contiguous()
            proxy=p[:,ids].sum(1).clamp_min(1.e-7).log2()
            truth=x.square().sum((0,2)).clamp_min(1.e-14).log2()*.5
            proxy-=proxy.mean()
            truth-=truth.mean()
            rank=(pos//8192%8)*8+torch.arange(64)//8
            yield h,p,x,live,vv,vg,values,vc,rank,proxy,truth,weights,a


def fit(sources,idx,banks):
    import torch
    count=torch.zeros((4,64),dtype=torch.float64)
    fit=torch.zeros((4,64,2),dtype=torch.float64)
    for domain in TRAIN:
        frame=read(sources[domain],idx)
        for h,_,_,live,_,_,_,_,rank,proxy,truth,_,_ in frame_data(frame,idx,banks):
            ids=rank[live]
            count[h].index_add_(0,ids,torch.ones_like(ids,dtype=torch.float64))
            fit[h].index_add_(0,ids,torch.stack([truth,truth-.5*proxy],1)[live].double())
    # Shrink sparse bins to the constant 0 predictor. Each entry is a signed
    # quarter-bit coefficient stored in one byte. Neither task nor prompt IDs.
    table=(4*fit/(count[:,:,None]+16.)).round().clamp(-32,32).to(torch.int8)
    return dict(banks=banks,trained=TRAIN,coeff=table.tolist(),rows=int(count.sum()))


def offsets(table,h,rank,proxy,truth):
    import torch
    def limit(x):
        return (x-x.min()).round().clamp(0,4)
    learned=table[h,rank].float()/4.
    return dict(flat=proxy*0,offline=limit(learned[:,0]),sample=limit(proxy),
                factor=limit(learned[:,1]+.5*proxy),oracle=limit(truth),row=proxy*0)


def error_sums(d,y,dn,dm,start,stop):
    import torch
    prefix=torch.cat((dn-y*dm,dm),dim=-1).cumsum(0)
    z=torch.cat((torch.zeros_like(prefix[:1]),prefix))
    diff=z.index_select(0,stop)-z.index_select(0,start)
    restored=d+diff[:,:,128:]
    invalid=(restored<=0).any((1,2))|(~torch.isfinite(diff)).any((1,2))
    cost=diff[:,:,:128].square().sum(-1)/restored.squeeze(-1).clamp_min(1.e-16).square()
    return cost.double().sum(1).masked_fill_(invalid,1.e30)


def dense_sums(d,y,dn,dm):
    """All nonempty intervals using squared distances of prefix vectors.

    Same precision for the FP32 cumulative sum as error_sums(). The Gram
    product is double to avoid cancellation when the two ends are close.
    No interval crosses the causal boundary. Fixed order [start,stop).
    """
    import torch
    t=torch.cat((dn-y*dm,dm),dim=-1).cumsum(0)
    z=torch.cat((torch.zeros_like(t[:1]),t)).transpose(0,1).double().contiguous()
    g=z[:,:,:128]@z[:,:,:128].transpose(1,2)
    diag=g.diagonal(dim1=1,dim2=2)
    error=(diag[:,:,None]+diag[:,None,:]-2*g).clamp_min_(0.)
    mass=z[:,:,128]
    norm=d.double().view(-1,1,1)+(mass[:,None,:]-mass[:,:,None])
    invalid=(norm<=0.).any(0)
    ans=(error/norm.clamp_min_(1.e-16).square()).sum(0)
    left,right=torch.triu_indices(ans.size(0),ans.size(1),offset=1)
    return ans.masked_fill_(invalid|(~torch.isfinite(ans)),1.e30)[left,right]


def contract(x,live,exponent,vc,vg,per_row=False):
    import torch
    u=torch.exp2(-exponent)[None,:,None]
    # In real arithmetic both FP regions and S8 regions use u, then the
    # numerator and denominator cancel u at the terminal divide. Divide
    # here only for a common error coordinate, not a proposed extra EW.
    k=x*u
    amp=127./k.amax(2 if per_row else (1,2),keepdim=True).clamp_min(1.e-7)
    digits=(k*amp).round().clamp(0.,127.).to(torch.int8)
    mm=torch.stack([torch._int_mm(a,b) for a,b in zip(digits,vc)])
    assert mm.dtype==torch.int32
    real=amp*u
    p8=digits[:,live].float()
    return mm[:,live].float()/(real[:,live]*vg),p8.sum(2,keepdim=True)/real[:,live]


def evaluate(state,idx,nbanks,table,modes,dense=False):
    import torch
    n=(1+idx//48)*8192
    axes=choices((n-8192)//T)
    start=torch.tensor([i-1 for i,j in axes])
    stop=torch.tensor([i-1+j for i,j in axes])
    count=[0]*4
    energy=[0.]*4
    costs={mode:torch.zeros((4,len(axes)),dtype=torch.float64) for mode in modes}
    spread={mode:[0]*5 for mode in modes}
    if dense:
        assert "flat" in modes
        panels=(n-8192)//T-1
        envelope=torch.zeros((4,panels*(panels+1)//2),dtype=torch.float64)
    for h,p,x,valid,vv,vg,values,vc,rank,proxy,truth,_,_ in frame_data(state,idx,nbanks):
        d=p[valid].sum(1,keepdim=True)
        y=p[valid]@vv/d
        count[h]+=len(y)
        energy[h]+=float(y.square().sum(dtype=torch.double))
        plain=x[:,valid]@values
        mass=x[:,valid].sum(2,keepdim=True)
        shifts=offsets(table,h,rank,proxy,truth)
        for m in modes:
            e=shifts[m]
            hist=torch.bincount(e[valid].long(),minlength=5)
            spread[m]=[u+v for u,v in zip(spread[m],hist.tolist())]
            out,digit=contract(x,valid,e,vc,vg,m=="row")
            costs[m][h]+=error_sums(d,y,out-plain,digit-mass,start,stop)
            if m=="flat" and dense:
                envelope[h]+=dense_sums(d,y,out-plain,digit-mass)
    result=dict(count=count,energy=energy,hist=spread,cost={m:v.tolist() for m,v in costs.items()})
    if dense:
        ids=[(a,b) for a in range(1,panels+1) for b in range(1,panels+2-a)]
        cols=[ids.index(pair) for pair in axes]
        assert torch.allclose(envelope[:,cols],costs["flat"],rtol=1.e-4,atol=1.e-12)
        result["dense"]=envelope.tolist()
    return result


def read(folder,idx):
    import torch
    return torch.load(folder/f"tail-layer-{idx}.pt",map_location="cpu",weights_only=True)


def process(job):
    # One process owns one entire output file, including the fitted table.
    idx,root,banks,fit_banks,out,tasks,arm,threads,dense=job
    import torch
    torch.set_num_threads(threads)
    ts=time.monotonic()
    sources=names(root)
    path=out/f"gain-{idx}.json"
    assert not path.exists()
    training=fit(sources,idx,fit_banks)
    table=torch.tensor(training["coeff"],dtype=torch.int8)
    data=dict(idx=idx,fit=training,banks=banks,items={})
    for k in tasks:
        result=evaluate(read(sources[k],idx),idx,banks,table,arm,dense)
        data["items"][k]=result
    encoded=json.dumps(data,allow_nan=False,separators=(",",":"))
    with path.open("x") as f:
        f.write(encoded+"\n")
    print("GAIN_DONE",idx,round(time.monotonic()-ts,2),len(encoded),flush=True)
    return idx


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/states"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--banks",type=int,choices=(4,16,32),default=32)
    p.add_argument("--fit-banks",type=int,choices=(4,16,32),default=16)
    p.add_argument("--tasks",nargs="+",choices=TRAIN+CHECK,default=TRAIN+CHECK)
    p.add_argument("--modes",nargs="+",choices=NAMES,default=NAMES)
    p.add_argument("--ids",nargs="+",type=int,default=list(range(96,192)))
    p.add_argument("--workers",type=int,choices=range(1,9),default=4)
    p.add_argument("--threads",type=int,choices=range(1,5),default=2)
    p.add_argument("--dense",action="store_true")
    args=p.parse_args()
    assert __debug__ and len(args.ids)==len(set(args.ids)) and all(96<=j<192 for j in args.ids)
    jobs=[(i,args.root,args.banks,args.fit_banks,args.out,args.tasks,args.modes,args.threads,args.dense) for i in args.ids]
    args.out.mkdir()
    start=time.monotonic()
    if args.workers==1:
        result=list(map(process,jobs))
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(args.workers) as pool:
            result=list(pool.imap_unordered(process,jobs))
    assert sorted(result)==sorted(args.ids)
    print("GAIN_COMPLETE",len(result),round(time.monotonic()-start,1),flush=True)
