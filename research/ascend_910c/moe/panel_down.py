"""Compare exact four-slice Down schedules. Group fused writes by output column."""
import json
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import dma_runtime as dma
import ordered_down
from decode_bench import graphify
from moe_columns import N,D,Stripe,load,prepare,column
from panel_tiles import traffic


def packed(x):
    return x.view(N,4,512).transpose(0,1).contiguous().view(N,D)


def run(data, xs, layer, args, rank, measure, collect, same):
    original=data["partial"].to(xs[0].device)
    merged=data["output"].to(xs[0].device)
    reference_local=packed(original)
    reference_tp=packed(merged)
    x,w,s,ws,plan,ids,acc=prepare(xs)[0]
    dma.launch({"half":ordered_down.BINDINGS["scaled"]},"half",x,w,s,ws,plan,ids,acc)
    integer=packed(acc.view(torch.int32))
    inputs=(x,w,s,ws,plan,ids,acc)
    sizes=xs[4].reshape(-1).cpu().tolist()
    assert len(sizes)==128 and sum(sizes)==262144
    bench={}
    variants={}
    evidence={}
    sched={}
    if len(args.down_panel)!=len(set(args.down_panel)) or "base" not in args.down_panel:
        raise ValueError("--down-panel expects distinct names, including base")
    physical=None
    for tag in args.down_panel:
        if not tag.isalnum():
            raise ValueError("expect an alphanumeric directory")
        root=Path("/columns")/tag
        spec=json.loads((root/"index.json").read_bytes())["settings"]
        sched[tag]=traffic(sizes,spec["bundle"],spec.get("paired","off"))
        source=xs
        if "weight_layout" in spec:
            from moe_nz import replay_nz
            if physical is None:
                physical=replay_nz(xs[1])
            source=(xs[0],physical,*xs[2:])
        inst=load(root,512,inputs)
        assert inst[2]["down"] not in [s["down"] for s in evidence.values()]
        evidence[tag]=inst[2]
        variants[tag]=Stripe(root,[512]*4,dist.group.WORLD,"overlap",packed=True)

        def before(marker=None,audit=False,key=tag,obj=inst,params=source):
            a,inv=prepare(params)
            if marker:
                marker("metadata")
            storage=torch.empty_like(reference_local).view(4,N,512)
            for i in range(4):
                column(a,inv,i*512,512,obj,storage[i])
                if marker:
                    marker(f"part{i}")
            if audit:
                same(a[-1].view(torch.int32),integer,"int32 "+key)
            return storage.view(N,D)

        def joint(marker=None,v=variants[tag],params=source):
            return v.run(params,marker)

        same(before(audit=True),reference_local,"local "+tag)
        part,out=variants[tag].run(source,keep=True)
        same(part,original,"pre-TP "+tag)
        same(out,reference_tp,"TP "+tag)
        for name,func,expected in (("local",before,reference_local),("packed",joint,reference_tp)):
            if args.panel_boundary not in ("both",name):
                continue
            key=name+":"+tag
            if args.operator_graph:
                op=graphify(func,1)
            else:
                op=func
            same(op(None),expected,key)
            bench[key]=op
        print("PANEL_MATCH",rank,layer,tag,flush=True)
    samples=measure(bench,args.reps,args.inner)
    if args.trace:
        collect(bench,layer)
    for name,func in bench.items():
        same(func(None),reference_local if name.startswith("local:") else reference_tp,name)
    ms={name:round(median(x["ms"]/x["inner"] for x in samples if x["name"]==name),6)
        for name in bench}
    print("PANEL_TIMING",rank,layer,ms,flush=True)
    return dict(layer=layer,graph=args.operator_graph,bitwise=True,compiled=evidence,
                logical_512=sched,samples=samples,summarized=ms,
                variants={k:v.summary() for k,v in variants.items()})
