"""CPU numerical audit of moving a power-of-two row multiplier into the LUT.

This makes the producer more expressive than the installed K640. At present
the EW limits are scalar per 64 rows. Treat row-wise limits as a hypothetical
interface, *not* a measured implementation. Never change a captured tensor.
"""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
import time

from row_compensation import names,read,frame_data,contract,offsets,CHECK,T

LABELS=("flat","offline","sample","factor","oracle")


def evaluate(state,idx,nbanks,table,selected):
    import torch
    ctx=(idx//48+1)*8192
    guard=.05*2.**(-int(state.get("guard_shift",4)))
    g={tag:[0.,0.,0.,0.,0,0,0,0] for tag in LABELS}
    count=0
    power=0.
    # Compare the same untouched V and the same complete signed INT8 QK.
    for h,p,_,mask,v,vg,_,vc,rank,proxy,truth,weights,a in frame_data(state,idx,nbanks):
        target=p[mask]@v/p[mask].sum(1,keepdim=True)
        count+=len(target)
        power+=float(target.square().sum(dtype=torch.double))
        offsets_=offsets(table,h,rank,proxy,truth)
        pos=selected[h]>>6
        width=selected[h]&63
        lo=(1+pos)*T
        hi=lo+width*T
        panel=vc[pos:pos+width]
        assert hi<=(ctx-8192)//T*T

        def result(q):
            # Use the same P codes in the denominator and numerator.
            # Sum positive terms separately to avoid cancellation noise.
            if not width:
                den=q[mask].sum(1,keepdim=True)
                return q[mask]@v/den,den
            ix=q[:,lo:hi].reshape(64,width,T).transpose(0,1).contiguous()
            u=torch.zeros(64)
            c,d=contract(ix,mask,u,panel,vg)
            qa=q[mask,:lo]
            qb=q[mask,hi:]
            den=d.sum(0)+qa.sum(1,keepdim=True)+qb.sum(1,keepdim=True)
            return (c.sum(0)+qa@v[:lo]+qb@v[hi:])/den,den

        for label in LABELS:
            e=offsets_[label]
            u=torch.exp2(-e[:,None])
            ideal_q=p*u
            # The real lookup includes finite-range input and FP16 rounding.
            q=weights(a+e[:,None]*math.log(2.)) if e.any() else p
            base=q[mask]@v/q[mask].sum(1,keepdim=True)
            ideal,_=result(ideal_q)
            folded,mass=result(q)
            assert torch.isfinite(q).all() and torch.isfinite(folded).all() and (mass>0).all()
            delta=(base-target,ideal-target,folded-target,folded-ideal)
            stats=g[label]
            for col,d in enumerate(delta):
                stats[col]+=float(d.square().sum(dtype=torch.double))
            stats[4]+=int((mass<guard).sum())
            stats[5]+=int((mass<guard*u[mask]).sum())
            stats[6]+=int((e[mask]>0).sum())
            stats[7]+=int((q[mask].sum(1)<guard).sum())
    assert g["flat"][0]==g["flat"][3]==0 and g["flat"][1]==g["flat"][2]
    return dict(values=g,power=power,rows=count,low=guard)


def process(t):
    idx,root,plans,coeff,nbanks,threads,out=t
    import torch
    torch.set_num_threads(threads)
    begin=time.monotonic()
    sources=names(root)
    v=torch.tensor(coeff,dtype=torch.int8)
    assert v.shape==(4,64,2)
    rows={k:evaluate(read(sources[k],idx),idx,nbanks,v,plans) for k in CHECK}
    with (out/f"fold-{idx}.json").open("x") as f:
        json.dump(dict(idx=idx,rows=rows,plans=plans,banks=nbanks),f,allow_nan=False)
    print("FOLD_ONE",idx,round(time.monotonic()-begin,2),flush=True)
    return idx


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("/states"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gain",type=Path,default=Path("gains"))
    p.add_argument("--inputs",type=Path,default=Path("region_inputs.json"))
    p.add_argument("--ids",type=int,nargs="+",default=list(range(96,192)))
    p.add_argument("--threads",type=int,choices=range(1,5),default=2)
    p.add_argument("--workers",type=int,choices=range(1,9),default=6)
    p.add_argument("--banks",type=int,choices=(4,16,32),default=32)
    args=p.parse_args()
    assert __debug__ and len(args.ids)==len(set(args.ids)) and all(96<=i<192 for i in args.ids)
    args.out.mkdir()
    start=time.monotonic()
    p=json.loads(args.inputs.read_bytes())["active"]
    jobs=[]
    for i in args.ids:
        rec=json.loads((args.gain/f"gain-{i}.json").read_bytes())
        assert rec["idx"]==i
        jobs.append((i,args.root,p[i-96],rec["fit"]["coeff"],args.banks,args.threads,args.out))
    if args.workers==1:
        dst=list(map(process,jobs))
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(args.workers) as pool:
            dst=list(pool.imap_unordered(process,jobs))
    assert sorted(dst)==sorted(args.ids)
    print("FOLD_DONE",len(dst),round(time.monotonic()-start,1),flush=True)
