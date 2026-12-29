"""M25 counterfactuals. Invalid outputs never enter the model or a speedup claim."""
import json
from pathlib import Path
import torch
import ffn_ops as ops
import ffn_output
import ffn_round
from ffn_isa import inspect
from moe_next import binary_id
from bench_five import paired


def one(d,meta,key,handle):
    if key=="s296":
        return ops.down(d["mid"],d["scale"],d["dw"],d["dws"],meta,handle)
    bk,warps,keep=(128,8,0)
    if key=="k64": bk=64
    elif key=="k64w4": bk,warps=64,4
    elif key=="k128w4": warps=4
    elif key in ("half","byte","word"):
        keep=("half","byte","word").index(key)+1
    else: assert key=="full"
    dtype=(torch.bfloat16,torch.bfloat16,torch.int8,torch.int32)[keep]
    dest=torch.empty((65536,2048),device=d["x"].device,dtype=dtype)
    h=ffn_output._output[(ops.TILES*16,)](
        d["mid"],d["dw"],d["scale"],d["dws"],*meta,dest,
        False,True,False,bk,keep,num_warps=warps,num_stages=2,enable_fp_fusion=False)
    if handle is not None: handle["down"]=h
    return dest


def study(paths,r,args,load):
    r.update(diagnostic_only=True,controls={
        "gate":"skip_sigmoid and sink invalid, store 96 MiB per launch",
        "down":"half, byte and word invalid, store 256, 128 and 512 MiB per launch",
        "attribution":"Includes compiler scheduling, register count and LDS changes. Never sum these deltas."})
    modes={"s296":-1,"full":1,"skip_sigmoid":6,"sink":7}
    down=["s296","full","k64","k128w4","k64w4","half","byte","word"]
    for path in paths:
        d=load(path)
        meta=ops.maps(d["counts"])
        c=dict(site=d["call"],checks={})
        def launch(part,key,handles=None):
            if part=="down": return one(d,meta,key,handles)
            return ffn_round.gate(d,meta,d["xs"],modes[key],handles)
        for part,keys in (("gate",modes),("down",down)):
            ref=launch(part,"s296")
            if part=="down": assert torch.equal(ref,d["down"])
            for k in keys:
                h={}
                v=launch(part,k,h)
                z=binary_id(h[part])
                ident=part+"_"+k
                if k=="s296": assert z==r["reference"][part]
                assert r["binaries"].setdefault(ident,z)==z
                if z["sha256"] not in r["isa"]:
                    a=inspect(h[part])
                    assert a["static"].get("v_mmac_i32_16x16x32_i8",0)>0
                    r["isa"][z["sha256"]]=a
                if k not in ("half","byte","word","skip_sigmoid","sink"):
                    assert torch.equal(v.view(torch.int16),ref.view(torch.int16)),ident
                    c["checks"][ident]="bitwise"
                del v
            del ref
            # Arbitrary bit sinks may encode NaNs. Assert integer equality
            # through capture and replay, without changing the producer.
            def timed(k):
                y=launch(part,k)
                return y.view(torch.int16) if k in ("half","sink") else y
            methods={k:lambda j=k:timed(j) for k in keys}
            c[part],vals=paired(methods,rounds=r["rounds"],burst=args.burst)
            if part=="down":
                # Three different output widths must keep the very same dot.
                assert torch.equal(vals["half"].view(torch.int16),vals["word"].to(torch.int16))
                assert torch.equal(vals["byte"],vals["word"].to(torch.int8))
            print("M25",part,c["site"],c[part]["median_us"],flush=True)
            del vals
        r["tests"].append(c)
    r["verified"]=True
    Path("ffn-sink.json").write_text(json.dumps(r,allow_nan=False)+"\n")
