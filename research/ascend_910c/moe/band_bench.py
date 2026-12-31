"""Isolate scheduling, preserving the exact original Cube and selected vector."""
from hashlib import sha256
from statistics import median

import torch
import torch_npu

from c8_fixpipe_runtime import C8Fixpipe
from c8_pipeline_runtime import C8Pipeline
from decode_bench import graphify
from moe_bands import Partition
from vector_option import for_replay


def run(data,layer,args,rank,measure,collect):
    if not args.operator_graph or not args.vector or len(set(args.bands))!=len(args.bands):
        raise ValueError("provide unique schedules and the chosen graph/vector")
    torch.npu.config.allow_internal_format=True
    dev=f"npu:{rank}"
    def get(name):
        return data[name].to(dev)
    routes=get("x")
    weights=torch_npu.npu_format_cast(get("gate_w"),29)
    assert torch_npu.get_npu_format(weights)==29
    ends=get("ends")
    call=(routes,weights,get("gate_ws"),ends,get("xs"))
    expected=[get(k) for k in ("hidden","q","s")]
    splits=data["ends"].flatten().tolist()
    assert len(splits)==128 and splits[-1]==routes.shape[0]==262144
    pipe=C8Pipeline(C8Fixpipe(),8)
    pipe.vector=for_replay(args.vector,pipe.vector)
    plans={k:Partition(k,pipe) for k in args.bands}
    def check(name,out):
        for k,(a,b) in enumerate(zip(out,expected)):
            if not (a.shape==b.shape and a.dtype==b.dtype and
                    torch.equal(a.view(torch.uint8),b.view(torch.uint8))):
                raise ValueError(("gate band mismatch",name,rank,layer,k))
    funcs={}
    for key,impl in [("base",pipe),*plans.items()]:
        def f(entry=impl):
            x,gain,q,s=entry.run(*call)
            assert gain==data["gain"]
            return x,q,s
        check(key,f())
        funcs[key]=graphify(f,1)
        check(key,funcs[key](None))
    rows=measure(funcs,args.reps,args.inner)
    if args.trace:
        collect(funcs,layer)
    for key,graph in funcs.items():
        check(key,graph(None))
    ms={k:round(median(r["ms"]/r["inner"] for r in rows if r["name"]==k),6) for k in funcs}
    print("BAND_MS",rank,layer,ms,flush=True)
    def counts(ranges):
        return [int(splits[j-1]-(splits[i-1] if i else 0)) for i,j in ranges]
    parts={"base":counts((i,i+16) for i in range(0,128,16))}
    parts.update({k:counts(p.bands) for k,p in plans.items()})
    return dict(layer=layer,graph=True,bitwise=True,bands=parts,samples=rows,summarized=ms,
                cube_digest=sha256(pipe.cube.binary).hexdigest(),
                vector_digest=sha256(pipe.vector.binary).hexdigest())
