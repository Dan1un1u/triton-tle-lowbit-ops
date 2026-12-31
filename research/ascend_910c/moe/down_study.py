"""Change just the mixed Down object, keeping restore, order and HCCL fixed."""
from __future__ import annotations
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

import dma_runtime as dma
import ordered_down
import route_fast
from moe_columns import load, prepare


def run(data, xs, layer, args, rank, measure, collect, same):
    original=data["partial"].to(xs[0].device)
    owner=data["output"].to(xs[0].device)
    assert str(ordered_down.FAST["restore"])=="4",ordered_down.FAST
    ref=ordered_down.BINDINGS["scaled"]
    probes={"base":ref}
    evidence={"base":sha256(ref.asm["npubin"]).hexdigest()}
    test,inv=prepare(xs)
    for name in args.down_matrix:
        if not name.isalnum():
            raise ValueError("test variant names must be alphanumeric")
        handle,_,record=load(Path("/columns")/name,2048,test)
        assert record["down"] not in evidence.values()
        probes[name]=handle
        evidence[name]=record["down"]

    def step(name,mark=None,audit=False):
        (x,w,s,ws,plan,ids,acc),inv=prepare(xs)
        if mark:
            mark("metadata")
        dma.launch({"half":probes[name]},"half",x,w,s,ws,plan,ids,acc)
        if mark:
            mark("down")
        if audit:
            same(acc.view(torch.int32),reference.view(torch.int32),"INT32 accumulator "+name)
        out=route_fast.restore(4,acc.view(torch.int32),inv)
        if mark:
            mark("restore")
        if audit:
            same(out,original,"local "+name)
        dist.all_reduce(out)
        if mark:
            mark("tp")
        return out

    def reference_acc():
        x,w,s,ws,plan,ids,acc=test
        dma.launch({"half":ref},"half",x,w,s,ws,plan,ids,acc)
        return acc
    reference=reference_acc()
    funcs={}
    for k in probes:
        same(step(k,audit=True),owner,"sum "+k)
        print("EXACT_DOWN",rank,layer,k,evidence[k][:12],flush=True)
        funcs[k]=lambda mark,key=k:step(key,mark)
    if args.operator_graph:
        from decode_bench import graphify
        funcs={k:graphify(lambda op=fn:op(None),1) for k,fn in funcs.items()}
    rows=measure(funcs,args.reps,args.inner)
    if args.trace:
        collect(funcs,layer)
    for k,fn in funcs.items():
        same(fn(None),owner,"after "+k)
        same(step(k,audit=True),owner,"recheck "+k)
    groups={k:[r for r in rows if r["name"]==k] for k in funcs}
    us={k:round(median(r["ms"]*1e3/r["inner"] for r in batch),2) for k,batch in groups.items()}
    spans={k:{label:round(median(r["timeline_ms"][label]*1000/r["inner"] for r in batch),3)
            for label in batch[0]["timeline_ms"]} for k,batch in groups.items()}
    print("DOWN_US",rank,layer,us,spans,flush=True)
    return dict(layer=layer,graph=args.operator_graph,bitwise=True,compiled=evidence,
                samples=rows,summarized=us,stage_us=spans)
