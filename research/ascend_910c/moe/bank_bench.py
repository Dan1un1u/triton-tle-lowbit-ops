"""One shared backing allocation for controlled Down address and clear experiments."""
from pathlib import Path
from statistics import median

# Initial clear width (in 64 MiB planes), actual sequence of offsets in that
# same allocation, and producer of the three subsequent resets. Every run
# owns four distinct BF16 destinations and uses identical weights and scales.
CASES={
    "bulk4": (4,(0,1,2,3),None),
    "late4": (1,(0,1,2,3),"fill"),
    "late2": (1,(0,1,0,1),"fill"),
    "adj2":  (1,(0,0,1,1),"fill"),
    "late1": (1,(0,0,0,0),"fill"),
    "fused1":(1,(0,0,0,0),"front16"),
    "extra1":(4,(0,0,0,0),"front16"),
}


def schedule(name):
    slots,path,reset=CASES[name]
    if len(path)!=4 or slots not in (1,4) or max(path)>=4 or min(path)<0 or path[0]:
        raise ValueError("invalid scratch plan")
    if reset is None:
        if slots!=4 or path!=(0,1,2,3):
            raise ValueError("no reset for a reused plane")
    elif reset=="front16":
        if any(path):
            raise ValueError("front16 recycles its own previous plane")
    elif reset!="fill":
        raise ValueError("unknown release")
    return dict(prefix=slots,offsets=list(path),reset=reset)


def run(data,xs,layer,args,rank,measure,collect,same):
    import torch
    import torch.distributed as dist
    import dma_runtime as dma
    import ordered_down
    import moe_bins
    import moe_fold
    from decode_bench import graphify
    from moe_columns import N,D,column,load,prepare
    from moe_nz import replay_nz
    from panel_down import packed

    if not args.operator_graph or args.inner!=2 or args.reps<2:
        raise ValueError("require graph replay, paired samples and --inner 2")
    dev=xs[0].device
    local=packed(data["partial"].to(dev))
    whole=packed(data["output"].to(dev))
    hist=torch.empty((48,2,128),device=dev,dtype=torch.int32)
    moe_bins.invoke("moe_expand","moe_prefix_match",48,data["topk_ids"].to(dev),hist)
    src=xs[0],replay_nz(xs[1]),*xs[2:]
    baseline,_=prepare(xs)
    dma.launch({"half":ordered_down.BINDINGS["scaled"]},"half",*baseline)
    expected=packed(baseline[-1].view(torch.int32)).view(4,N,512)
    obj=load(Path("/columns/base"),512,baseline)
    del baseline
    counts,bm,clear=src[4],src[7],src[8]
    # Keep identical physical input and output pointers between arms. No clock
    # includes a change in reserved memory or device allocation of these arrays.
    plan,storage=moe_fold.allocate(counts,bm,D)
    arena=storage.view(4,N,512)
    output=torch.empty((4,N,512),dtype=torch.bfloat16,device=dev)
    if storage.untyped_storage().nbytes()!=4*N*512*4 or output.untyped_storage().nbytes()!=4*N*512*2:
        raise ValueError("workspace not dense")
    stats={}
    verified={}
    ops={}
    ref={}
    programs={}
    parts=[(k*512,512) for k in range(4)]

    def make(name,comm):
        cfg=schedule(name)
        slots=cfg["prefix"]
        mode=cfg["reset"]
        counters=stats[name]
        def apply(audit=False):
            # Poison shared memory just before each cold numerical check.
            if audit:
                storage.fill_(7)
                output.fill_(11)
            moe_fold.launch(counts,bm,clear,plan,arena[:slots])
            coeff,ids,inv=moe_fold.fold(src,hist)
            common=(src[0],src[1],coeff,src[3],plan,ids)
            if audit:
                # Only the requested prefix is ready here. Late resets happen
                # when the next plane is first consumed. Verify both halves
                # rather than requiring the poisoned, untouched suffix to be zero.
                moe_fold.verify_reference(src,common+(arena[:slots],),inv)
                if slots<4:
                    assert torch.equal(arena[slots:],torch.full_like(arena[slots:],7))
            transfers=[]
            observed=[]
            for i,j in enumerate(cfg["offsets"]):
                buffer=arena[j] if mode else storage
                def check(values):
                    offset=values.data_ptr()-storage.data_ptr()
                    assert offset==j*(N*512*4) and values.shape==(N,512)
                    same(values,expected[i],name+" INT32 "+str(i))
                    observed.append(offset//(N*512*4))
                y=column(common+(buffer,),inv,i*512,512,obj,output[i],
                         reuse=mode,audit=check if audit else None)
                if audit:
                    assert y.data_ptr()==output.data_ptr()+i*(N*512*2)
                    same(y,local.view(4,N,512)[i],name+" restored "+str(i))
                    if i<3 and mode=="front16":
                        assert torch.equal(buffer.view(torch.int32),torch.zeros_like(buffer,dtype=torch.int32))
                if comm:
                    handle=dist.all_reduce(y,group=dist.group.WORLD,async_op=True)
                    transfers.append(handle)
                    counters["collectives"]+=1
            for handle in transfers:
                handle.wait()
                counters["complete"]+=1
            if comm:
                counters["layers"]+=1
            if audit:
                assert observed==cfg["offsets"]
                verified[name]["packed" if comm else "local"]=dict(cfg,observed=observed,
                    checked_int32=N*D,checked_bf16=N*D,shared_bytes=storage.numel()*4,send_bytes=output.numel()*2)
            return output.view(N,D)
        return apply

    for name in CASES:
        stats[name]=dict(mode="overlap",packed=True,additional_weights=0,parts=parts,
                         collectives=0,complete=0,layers=0,objects=[obj[2]])
        programs[name]=obj[2]
        verified[name]={}
        for kind,want in (("local",local),("packed",whole)):
            k=kind+":"+name
            compute=make(name,kind=="packed")
            same(compute(True),want,k+" outside capture")
            fn=graphify(compute,1)
            assert fn(None).data_ptr()==output.data_ptr()
            same(fn(None),want,k+" replay")
            ops[k]=fn
            ref[k]=want
        print("BANK_MATCH",rank,layer,name,flush=True)
    samples=measure(ops,args.reps,args.inner)
    if layer==args.layers[0]:
        for metric in args.bank_metrics:
            collect(ops,str(layer)+"-"+metric,metric=metric)
    for k,fn in ops.items():
        same(fn(None),ref[k],k+" post timing")
    medians={k:round(median(s["ms"]/s["inner"] for s in samples if s["name"]==k),6) for k in ops}
    active={s:d for (file,s,_),(_,d) in moe_bins.CACHE.items() if file in ("moe_expand","moe_fold","moe_reclaim")}
    print("BANK_TIMING",rank,layer,medians,flush=True)
    return dict(layer=layer,graph=True,bitwise=True,compiled=programs,verified=verified,
                variants=stats,samples=samples,summarized=medians,active=active,
                metrics=args.bank_metrics if layer==args.layers[0] else [])
