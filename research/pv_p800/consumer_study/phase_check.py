"""Distinguish lost mass from LUT phase when moving the learned gain upstream.

CPU-only counterfactual. Keep current integer windows, the stored guard mask,
and all query/key/value tensors fixed. No code here changes the device.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import math
import time

from row_compensation import names,read,frame_data,contract,offsets,CHECK,T

TICK=22./32.
STEPS=(("log",0,math.log(2.)),("grid",0,TICK),("log2",2,math.log(2.)),
       ("grid2",2,TICK),("grid4",4,TICK))


def evaluate(state,idx,coeff,table):
    import torch
    ctx=(1+idx//48)*8192
    guard=.05*2.**(-int(state.get("guard_shift",4)))
    # Columns: LUT-only SSE, mixed SSE, low-denominator rows, count
    # of rows with weights in the high band, lost weight mass,
    # and total live weight mass in units of the ORIGINAL probability.
    values={tag:[0.,0.,0,0,0.,0.] for tag,_,_ in STEPS}
    rows=0
    power=0.
    patches=[0.,0.,0.,0.]
    for h,p,_,valid,v,vg,_,vc,rank,proxy,truth,weights,a in frame_data(state,idx,32):
        def reference(q):
            return (q@v)/q.sum(1,keepdim=True)
        P=p[valid]
        ref=reference(P)
        rows+=len(ref)
        power+=float(ref.square().sum(dtype=torch.double))
        e=offsets(coeff,h,rank,proxy,truth)["factor"]
        pos=table[h]>>6
        width=table[h]&63
        lo=(1+pos)*T
        hi=lo+width*T
        assert hi<=(ctx-8192)//T*T
        def mixed(q):
            if not width:
                mass=q[valid].sum(1,keepdim=True)
                return reference(q[valid]),mass
            ix=q[:,lo:hi].reshape(64,width,T).transpose(0,1).contiguous()
            num,den=contract(ix,valid,torch.zeros(64),vc[pos:pos+width],vg)
            qa=q[valid,:lo]
            qb=q[valid,hi:]
            total=den.sum(0)+qa.sum(1,keepdim=True)+qb.sum(1,keepdim=True)
            return (num.sum(0)+qa@v[:lo]+qb@v[hi:])/total,total

        def sse(z):
            return float((z-ref).square().sum(dtype=torch.double))
        for tag,origin,step in STEPS:
            offset=(e[:,None]-origin)*step
            q=weights(a+offset)
            Q=q[valid]
            x,d=mixed(q)
            assert (d>0).all() and torch.isfinite(x).all() and torch.isfinite(q).all()
            hit=values[tag]
            hit[0]+=sse(reference(Q))
            hit[1]+=sse(x)
            hit[2]+=int((d<guard).sum())
            # This is a high-weight exposure indicator in the final weight
            # coordinate. Do not use it as a count of actual device fallbacks.
            hit[3]+=int((Q.amax(1)>=32768.).sum())
            hit[4]+=float(((Q==0)*P).sum(dtype=torch.double))
            hit[5]+=float(P.sum(dtype=torch.double))
            if tag=="log":
                ideal=P*torch.exp2(-e[valid,None])
                # Only replace the masked coordinates with the value they
                # would have if scaling occurred AFTER the original lookup.
                # Evaluate the entire denominator for every ablation.
                zero=(Q==0)&(ideal>0.)
                small=(Q<2.**-14)|(ideal<2.**-14)
                for j,mask in enumerate((zero,small,~small)):
                    patches[j]+=sse(reference(torch.where(mask,ideal,Q)))
                patches[3]+=sse(reference(ideal))
    assert patches[3]<power*1.e-10
    return dict(rows=rows,power=power,stats=values,probes=patches)


def one(job):
    idx,root,out,table,gain,threads=job
    import torch
    start=time.monotonic()
    torch.set_num_threads(threads)
    rec=json.loads((gain/f"gain-{idx}.json").read_bytes())
    assert rec["idx"]==idx and rec["banks"]==32
    src=names(root)
    coeff=torch.tensor(rec["fit"]["coeff"],dtype=torch.int8)
    assert coeff.shape==(4,64,2)
    items={tag:evaluate(read(src[tag],idx),idx,coeff,table) for tag in CHECK}
    with (out/f"phase-{idx}.json").open("x") as f:
        json.dump(dict(idx=idx,table=table,entries=items),f,allow_nan=False,separators=(",",":"))
    print("PHASE_ONE",idx,round(time.monotonic()-start,2),flush=True)
    return idx


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("/states"))
    p.add_argument("--gain",type=Path,default=Path("gains"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inputs",type=Path,default=Path("region_inputs.json"))
    p.add_argument("--ids",type=int,nargs="+",default=list(range(96,192)))
    p.add_argument("--threads",type=int,choices=range(1,5),default=2)
    p.add_argument("--workers",type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    assert __debug__ and len(set(args.ids))==len(args.ids) and all(96<=i<192 for i in args.ids)
    table=json.loads(args.inputs.read_bytes())["active"]
    args.out.mkdir()
    jobs=[(i,args.root,args.out,table[i-96],args.gain,args.threads) for i in args.ids]
    from multiprocessing import get_context
    t=time.monotonic()
    with get_context("spawn").Pool(args.workers) as pool:
        done=list(pool.imap_unordered(one,jobs))
    assert sorted(done)==sorted(args.ids)
    print("PHASE_DONE",len(done),round(time.monotonic()-t,2),flush=True)
