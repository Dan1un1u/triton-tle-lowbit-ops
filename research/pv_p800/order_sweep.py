"""All variants dispatch the same 224 paired tasks and 64 singles in two launches.

Never change the task descriptors or storage layout. Compare numerator, mass,
peaks, flags and normalized result bit-for-bit before collecting device graphs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch
from probe_history import setup, full, measure, SYMBOL, NATIVE, STEM, SdnnKernel
from mixed_stripe_grid import _task_order
from pv_features import COUNT, layer_budget, recent_layer


def tasks(value):
    return 2*(~value) if value<0 else value


def cost(value,context,caps,ratio=1.72):
    group=tasks(value)
    keys=context-8192+group//32*512
    # Cost model only, in units of full K640 panels, plus the causal fringe.
    head=group//8%4
    cut=min(caps[head],COUNT or 64)
    panels=keys/640 + ((group%8)+(2 if value<0 else 1))/10
    return (ratio if value<0 else 1.)*(panels-.23*cut+1.2)


def alternate(current,context,caps):
    base=list(current)
    yield "baseline",base
    order=sorted(base,key=lambda d:cost(d,context,caps),reverse=True)
    yield "by_cost",order
    yield "reverse",list(reversed(order))
    yield "by_head",sorted(base,key=lambda d:(tasks(d)//8%4,cost(d,context,caps)),reverse=True)
    yield "head_window",sorted(base,key=lambda d:(tasks(d)//32,tasks(d)//8%4,tasks(d)%8),reverse=True)
    yield "separate",sorted(base,key=lambda d:(d<0,tasks(d)%8,tasks(d)//8%4,tasks(d)//32),reverse=True)
    mixed=list(base)
    random.Random(800).shuffle(mixed)
    yield "random",mixed
    for width in (8,12,16,24):
        waves=[order[i:i+width] for i in range(0,len(order),width)]
        yield f"flip{width}",sum([(w if i%2==0 else list(reversed(w))) for i,w in enumerate(waves)],[])
        # Compare a static stride assignment to a greedy assignment.
        greedy=[]
        for part in (order[:192],order[192:]):
            times=[0.]*width
            lanes=[[] for _ in times]
            for x in part:
                lane=min((j for j in range(width) if len(lanes[j])<len(part)//width),key=times.__getitem__)
                times[lane]+=cost(x,context,caps)
                lanes[lane].append(x)
            greedy.extend([v for stage in zip(*lanes) for v in stage])
        yield f"greedy{width}",greedy


def replay(src,idx,op):
    state=torch.load(src,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(state[k].cuda() for k in ("q","k","v","qs","ks"))
    context=k.shape[1]
    layer=idx%48
    caps=layer_budget(layer) or (COUNT,)*4
    original=_task_order(q.device,context,224,512).tolist()
    assert len(original)==288
    table={}
    for label,order in alternate(original,context,caps):
        assert sorted(order)==sorted(original)
        table[label]=torch.tensor(order,device=q.device,dtype=torch.int32)
    y=torch.empty((8192,32,128),dtype=torch.bfloat16,device=q.device)
    flags=torch.empty((16,32),dtype=torch.int32,device=q.device)
    keep={}
    old=full._native_kernel
    def callback(*args,clusters,cores):
        first=args[14]
        if first>=288:
            return
        keep.update(num=args[6],mass=args[7],peak=args[9])
        order=table[keep["order"]]
        argv=(*args[:11],order,args[12],288,*args[14:])
        op(*argv,clusters=min(clusters,288-first),cores=cores)
        keep["calls"]+=1
    full._native_kernel=lambda sym,dev: callback if sym==NATIVE else old(sym,dev)
    try:
        t=full.build_compact(q,k,v,qs,ks,y,flags,SYMBOL,certified_v_gain=True,
            layer=layer,refine_peak=recent_layer(layer,context))
    finally:
        full._native_kernel=old
    ready,main,guard,_,finish=t.stages
    args=ready(prepare=True)
    def launch(key):
        keep.update(order=key,calls=0)
        main(args)
        assert keep["calls"]==2
    checked={}
    launch("baseline")
    for label,order in table.items():
        for key in ("num","mass","peak"):
            keep[key].fill_(float("nan"))
        launch(label)
        guard(args)
        finish(args)
        vals={k:v.cpu() for k,v in dict(num=keep["num"],mass=keep["mass"],peak=keep["peak"],guard=flags,y=y).items()}
        if label=="baseline":
            reference=vals
        assert all(torch.equal(x,reference[k]) for k,x in vals.items()),label
        checked[label]=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
    times=measure({label:lambda key=label:launch(key) for label in table})
    print(idx,"SCHEDULE",min(times,key=lambda k:times[k]["ms"]),{k:round(z["ms"],3) for k,z in times.items()})
    return dict(context=context,layer=layer,caps=caps,checked=checked,timing=times)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--layers",type=int,nargs="+",default=[96,143,144,146,148,162,166,191])
    p.add_argument("--input",type=Path,default=Path("/states/fast2/live-tensors"))
    args=p.parse_args()
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    op=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    result=dict(binary=hashlib.sha256(op.blob).hexdigest(),items={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.layers:
            result["items"][i]=replay(args.input/f"tail-layer-{i}.pt",i,op)
            Path("schedules.json").write_text(json.dumps(result,allow_nan=False))
