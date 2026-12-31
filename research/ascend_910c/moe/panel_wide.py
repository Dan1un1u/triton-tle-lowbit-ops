"""Direct NZ experiment. Keep four physical planes, vary Cube and HCCL cadence."""
from __future__ import annotations
import json
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

from decode_bench import graphify
from moe_columns import N,D,prepare,column,load
from moe_nz import replay_nz
from panel_down import packed
from panel_tiles import traffic
import dma_runtime
import ordered_down


# Each unit is a complete 512-column physical plane. The last control
# changes only when the first two planes are sent, not Cube scheduling.
SCHEDULES={"base":("1111","1111"), "first":("211","211"), "middle":("121","121"),
           "last":("112","112"), "both":("22","22"), "send":("1111","211")}


def run(data,xs,layer,args,rank,measure,collect,same):
    if not args.operator_graph or args.inner!=2 or len(set(args.wide_panel))!=len(args.wide_panel):
        raise ValueError("use two graph replays per arm")
    if "base" not in args.wide_panel or not set(args.wide_panel)<=set(SCHEDULES):
        raise ValueError("missing control or unknown arm")
    if dist.get_world_size()!=2:
        raise ValueError("single board TP2 only")
    original=packed(data["partial"].to(xs[0].device))
    expected=packed(data["output"].to(xs[0].device))
    saved,_=prepare(xs)
    dma_runtime.launch({"half":ordered_down.BINDINGS["scaled"]},"half",*saved)
    integer=packed(saved[-1].view(torch.int32))
    nz=replay_nz(xs[1])
    source=(xs[0],nz,*xs[2:])
    sizes=xs[4].reshape(-1).cpu().tolist()
    assert len(sizes)==128 and sum(sizes)==262144
    root=Path("/columns")
    spec=json.loads((root/"index.json").read_bytes())["settings"]
    if not (spec["widths"]==[512,1024] and spec["output_planes"]==512 and
            spec["weight_layout"]=="nz-bulk" and spec["paired"]=="reuse"):
        raise ValueError("expected physical plane output")
    implementation={i:load(root,i*512,saved) for i in (1,2)}
    assert implementation[1][-1]["restore"]==implementation[2][-1]["restore"]
    estimates={k:traffic(sizes,spec["bundle"],"reuse",panels=2*k) for k in (1,2)}
    del saved
    observed={}
    bench={}
    keys={}

    def execute(name,send,audit=False):
        meta=observed[name]
        inputs,inv=prepare(source)
        dense=torch.empty((4,N,512),device=source[0].device,dtype=torch.bfloat16)
        flights=[]
        begin=sent=0
        emitted=set()
        for index,n in enumerate(meta["cube"]):
            end=begin+n
            target=dense[begin] if n==1 else dense[begin:end]
            column(inputs,inv,begin*512,n*512,implementation[n],target)
            emitted.add(n)
            if send and sent+meta["tp"][len(flights)]==end:
                buf=dense[sent:end].view(-1)
                flights.append(dist.all_reduce(buf,group=dist.group.WORLD,async_op=True))
                sent=end
            begin=end
        if begin!=4 or (send and (len(flights)!=len(meta["tp"]) or sent!=4)):
            raise RuntimeError("invalid boundaries")
        for future in flights:
            future.wait()
        if audit:
            same(inputs[-1].view(torch.int32),integer,"int32 "+name)
        meta["objects"]=sorted(emitted)
        meta["calls"]+=1
        meta["issued"]+=len(flights)
        meta["completed"]+=len(flights)
        return dense.view(N,D)

    for name in args.wide_panel:
        cube,tp=SCHEDULES[name]
        observed[name]=dict(cube=list(map(int,cube)),tp=list(map(int,tp)),
                            calls=0,issued=0,completed=0)
        for edge,send,result in (("local",False,original),("packed",True,expected)):
            def launch(marker=None,arm=name,link=send):
                return execute(arm,link)
            key=edge+":"+name
            same(execute(name,send,audit=True),result,key+" initial")
            op=graphify(launch,1)
            same(op(None),result,key+" graph")
            bench[key]=op
            keys[key]=result
        print("WIDE_MATCH",rank,layer,name,flush=True)
    samples=measure(bench,args.reps,args.inner)
    if args.trace:
        collect(bench,layer)
    for key,op in bench.items():
        same(op(None),keys[key],"post "+key)
    timings={k:round(median(x["ms"]/x["inner"] for x in samples if x["name"]==k),6) for k in bench}
    print("WIDE_TIMES",rank,layer,timings,flush=True)
    return dict(layer=layer,graph=True,bitwise=True,compiled={k:v[-1] for k,v in implementation.items()},
                variants=observed,logical=estimates,samples=samples,summarized=timings)
