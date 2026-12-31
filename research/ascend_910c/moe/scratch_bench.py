"""Reuse a single 64 MiB accumulator without aliasing any outstanding HCCL send."""
from pathlib import Path
from statistics import median

CONTROLS=("lead8","lead16")
ARMS=("base",*CONTROLS,"fill","front8","front16","back8","back16")


def validate(arms):
    if (not arms or len(arms)<2 or arms[0]!="base" or
            len(set(arms))!=len(arms) or not set(arms)<=set(ARMS)):
        raise ValueError("use base followed by distinct plane controls")


def run(data,xs,layer,args,rank,measure,collect,same):
    import torch
    import torch.distributed as dist
    import dma_runtime as dma
    import ordered_down
    import moe_bins
    import moe_fold
    from decode_bench import graphify
    from moe_columns import N,D,Stripe,column,load,prepare
    from moe_nz import replay_nz
    from panel_down import packed

    validate(args.reclaim)
    if not args.operator_graph or args.inner!=2:
        raise ValueError("use --operator-graph --inner 2")
    device=xs[0].device
    original=data["partial"].to(device)
    local=packed(original)
    global_y=packed(data["output"].to(device))
    hist=torch.empty((48,2,128),device=device,dtype=torch.int32)
    moe_bins.invoke("moe_expand","moe_prefix_match",48,data["topk_ids"].to(device),hist)
    src=xs[0],replay_nz(xs[1]),*xs[2:]
    # The full-width reference uses independent, archived coefficient and weight preparation.
    control,_=prepare(xs)
    dma.launch({"half":ordered_down.BINDINGS["scaled"]},"half",*control)
    expected=packed(control[-1].view(torch.int32)).view(4,N,512)
    root=Path("/columns/base")
    obj=load(root,512,control)
    del control
    times={}
    verified={}
    targets={}
    stats={}
    compiled={}
    for name in args.reclaim:
        tail=name if name in CONTROLS else None
        mode=None if name=="base" or tail else name
        width=512 if mode else D
        instance=Stripe(root,[512]*4,dist.group.WORLD,"overlap",True,reuse=mode,tail=tail)
        checks=[]
        allocations=[]
        def project(kind=mode,w=width,audit=False,t=tail):
            state,inv=moe_fold.prepare(src,hist,width=w)
            buf=state[-1]
            if audit:
                moe_fold.verify_reference(src,state,inv)
                assert buf.numel()==N*w and buf.element_size()==4 and buf.untyped_storage().nbytes()==N*w*4
                allocations.append(buf.untyped_storage().nbytes())
            out=torch.empty((4,N,512),dtype=torch.bfloat16,device=device)
            for i in range(4):
                def verify(value):
                    same(value,expected[i],name+" sums "+str(i))
                    checks.append(value.numel())
                column(state,inv,i*512,512,obj,out[i],tail=t,reuse=kind,audit=verify if audit else None)
                if audit:
                    same(out[i],local.view(4,N,512)[i],name+" local "+str(i))
                    if i<3 and kind not in (None,"fill"):
                        if not torch.equal(buf.view(torch.int32),torch.zeros_like(buf,dtype=torch.int32)):
                            raise ValueError("dirty arena after restore")
            return out.view(N,D)
        def joined(job=instance):
            return job.run(src,hist=hist)
        same(project(audit=True),local,"local audit "+name)
        part,whole=instance.run(src,keep=True,hist=hist)
        same(part,original,"local before TP "+name)
        same(whole,global_y,"synchronized TP "+name)
        for boundary,fn,ref in (("local",project,local),("packed",joined,global_y)):
            key=boundary+":"+name
            op=graphify(fn,1)
            same(op(None),ref,key)
            times[key]=op
            targets[key]=ref
        stats[name]=instance.summary()
        stats[name]["fold"]=dict(hits=instance.folds,exact=instance.checked_folds,
                                  binary=moe_bins.CACHE[("moe_fold","moe_fold_tokens",48)][1])
        compiled[name]=obj[2]
        physical,=allocations
        verified[name]=dict(bytes=physical,checked=checks,cleared=3 if mode not in (None,"fill") else 0)
        print("PLANE_MATCH",rank,layer,name,flush=True)
    samples=measure(times,args.reps,args.inner)
    if args.trace:
        collect(times,layer)
    for name,fn in times.items():
        same(fn(None),targets[name],name+" post timing")
    ms={name:round(median(s["ms"]/s["inner"] for s in samples if s["name"]==name),6) for name in times}
    active={s:h for (obj,s,_),(_,h) in moe_bins.CACHE.items() if obj in ("moe_expand","moe_fold","moe_reclaim","moe_restore")}
    print("PLANE_TIMING",rank,layer,ms,flush=True)
    return dict(layer=layer,graph=True,bitwise=True,compiled=compiled,verified=verified,
                variants=stats,samples=samples,summarized=ms,active=active)
