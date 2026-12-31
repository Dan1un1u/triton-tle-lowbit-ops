"""Check the routed 32K inputs before and after each measured graph."""
from hashlib import sha256
from pathlib import Path
import json
from statistics import median

import torch
import torch_npu

from c8_fixpipe_runtime import NativeKernel, C8Fixpipe
from c8_pipeline_runtime import C8Pipeline, CubeBandArguments, enqueue
from decode_bench import graphify
from vector_option import for_replay


def approve(root,name,sim,config):
    rec=config[name]
    obj=root/(name+".o")
    digest=sha256(obj.read_bytes()).hexdigest()
    symbol=rec["symbol"]
    for rows in (128,101):
        report=sim/("m"+str(rows))/symbol/"stats.json"
        meta=json.loads(report.read_bytes())
        if meta["symbol"]!=symbol or meta["sha256"]!=digest or meta["status"]!="correct":
            raise ValueError("unconfirmed object "+name)
    return symbol,obj,digest


def run(data,layer,args,rank,measure,collect):
    if not args.operator_graph or args.vector is None:
        raise ValueError("use the deployed activation with --vector and --operator-graph")
    keys=["c8_fixpipe_band",*args.gate_band]
    if len(keys)!=len(set(keys)):
        raise ValueError("duplicate arm")
    dev=f"npu:{rank}"
    torch.npu.config.allow_internal_format=True
    x=data["x"].to(dev)
    w=torch_npu.npu_format_cast(data["gate_w"].to(dev),29)
    channels=data["gate_ws"].to(dev)
    ends,startscale=data["ends"].to(dev),data["xs"].to(dev)
    desired=tuple(data[k].to(dev) for k in ("hidden","q","s"))
    assert tuple(x.shape)==(262144,2048) and tuple(desired[0].shape)==(262144,768)
    pipe=C8Pipeline(C8Fixpipe(),8)
    pipe.vector=for_replay(args.vector,pipe.vector)
    packed,gain=pipe.serial.packed_scales(x,channels)
    assert gain==data["gain"] and packed.numel()==128*768
    root=Path("/gate-band")
    config=json.loads((root/"cases.json").read_bytes())
    info={}
    kernels={}
    for name in keys:
        if name not in config or not name.replace("_","").isalnum():
            raise ValueError("invalid probe")
        symbol,file,digest=approve(root,name,Path("/gate-sim"),config)
        obj=pipe.cube if name=="c8_fixpipe_band" else NativeKernel(symbol,file,"aic",24)
        if sha256(obj.binary).hexdigest()!=digest:
            raise ValueError("physical object mismatch")
        kernels[name]=obj
        info[name]=dict(symbol=symbol,sha256=digest)

    def raw(cube):
        hidden=torch.empty_like(desired[0])
        inputs=(x.data_ptr(),w.data_ptr(),packed.data_ptr(),ends.data_ptr(),hidden.data_ptr())
        stream=torch.npu.current_stream()
        for first in range(0,128,16):
            enqueue(cube,CubeBandArguments(*inputs,first,first+16),stream)
        return hidden

    def combined(cube):
        pipe.cube=cube
        hidden,actual,codes,scales=pipe.run(x,w,channels,ends,startscale)
        assert actual==gain
        return hidden,codes,scales

    def check(name,out):
        rows=out if isinstance(out,tuple) else (out,)
        assert len(rows)==(3 if name.startswith("chain:") else 1)
        for i,item in enumerate(rows):
            expected=desired[i]
            if item.dtype!=expected.dtype or item.shape!=expected.shape or not torch.equal(
                    item.view(torch.uint8),expected.view(torch.uint8)):
                raise ValueError((rank,layer,name,i,"output differs"))

    funcs={}
    for kind,fn in (("gate",raw),("chain",combined)):
        for name,cube in kernels.items():
            label=kind+":"+("base" if name==keys[0] else name)
            check(label,fn(cube))
            funcs[label]=graphify(lambda op=fn,entry=cube:op(entry),1)
            check(label,funcs[label](None))
    rows=measure(funcs,args.reps,args.inner)
    if args.trace:
        collect(funcs,layer)
    for label,run_one in funcs.items():
        check(label,run_one(None))
    ms={k:round(median(r["ms"]/r["inner"] for r in rows if r["name"]==k),6) for k in funcs}
    print("BAND_GATE_MS",rank,layer,ms,flush=True)
    return dict(layer=layer,graph=True,bitwise=True,bands=pipe.bands,samples=rows,
                widths=[2048,768,384],routes=262144,objects=info,summarized=ms,
                vector_digest=sha256(pipe.vector.binary).hexdigest())
