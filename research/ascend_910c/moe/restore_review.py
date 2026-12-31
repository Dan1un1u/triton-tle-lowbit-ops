"""Compare C8 restore arithmetic at identical local or cross-die boundaries."""
from statistics import median
import torch
import torch.distributed as dist
import dma_runtime as dma
import ordered_down
from decode_bench import graphify
from moe_columns import N,D,Stripe,load,prepare,writeback
from panel_down import packed
from pathlib import Path
import moe_bins


def run(data, xs, layer, args, rank, measure, collect, same):
    ref=data["partial"].to(xs[0].device)
    tp=packed(data["output"].to(xs[0].device))
    alt=packed(ref)
    state,inv=prepare(xs)
    x,w,s,ws,plan,ids,acc=state
    dma.launch({"half":ordered_down.BINDINGS["scaled"]},"half",x,w,s,ws,plan,ids,acc)
    integers=packed(acc.view(torch.int32)).view(4,N,512)
    _,kernel,proof=load(Path("/stripes"),512,state)
    hist=torch.empty((48,2,128),device=x.device,dtype=torch.int32)
    source=data["topk_ids"].to(x.device)
    moe_bins.invoke("moe_expand","moe_prefix_match",48,source,hist)
    bench={}
    results={}
    expected={}
    for tail in (None,"plain16","tile8","tile16","row8","row16"):
        name=tail or "base"
        direct=bool(tail and tail.startswith("row"))
        def restore(outkind=tail,dense=direct):
            buf=torch.empty_like(ref) if dense else torch.empty_like(integers,dtype=torch.bfloat16)
            for k in range(4):
                z=buf[:,k*512:(k+1)*512] if dense else buf[k]
                writeback(integers[k],inv,z,kernel,outkind)
            return buf.view(N,D)
        def add(key,func,target):
            same(func(),target,key)
            op=graphify(func,1)
            same(op(None),target,key)
            expected[key]=target
            bench[key]=op
        add("write:"+name,restore,ref if direct else alt)
        if name!="plain16":
            instance=Stripe("/stripes",[512]*4,tail=tail)
            add("local:"+name,lambda s=instance:s.run(xs),ref)
            results["local:"+name]=instance.summary()
        if not direct:
            instance=Stripe("/stripes",[512]*4,dist.group.WORLD,"overlap",True,tail=tail)
            add("packed:"+name,lambda s=instance:s.run(xs,hist=hist),tp)
            results["packed:"+name]=instance.summary()
        print("WRITEBACK_EXACT",rank,layer,name,flush=True)
    samples=measure(bench,args.reps,args.inner)
    if args.trace:
        collect(bench,layer)
    for name,fn in bench.items():
        same(fn(None),expected[name],name)
    ms={k:round(median(row["ms"]/row["inner"] for row in samples if row["name"]==k),6) for k in bench}
    print("WRITEBACK_TIMING",rank,layer,ms,flush=True)
    return dict(layer=layer,graph=True,bitwise=True,control=proof,variants=results,
                samples=samples,summarized=ms)
