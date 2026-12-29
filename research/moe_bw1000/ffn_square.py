"""S296 matrix scheduling diagnostics. Gate includes SwiGLU, Down starts after A8 encode."""
import ctypes as ct
from functools import lru_cache
import json
import gc
from pathlib import Path
import torch

from bench_five import paired
from ffn_native import library
import ffn_ops as ops
import moe_replay


@lru_cache(maxsize=1)
def square_call():
    lib,sig=library("ffn_matrix")
    fn=lib.ffn_square
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_void_p)]
    fn.restype=ct.c_int
    return fn,sig


def square(d,gate,mode,maps,c=None,s=None):
    if not mode:
        return ops.gate(d,maps) if gate else ops.down(c,s,d["dw"],d["dws"],maps)
    y=torch.empty((65536,768 if gate else 2048),dtype=torch.bfloat16,device=d["x"].device)
    ts=(d["x"],d["w"],d["xs"],d["ws"]) if gate else (c,d["dw"],s,d["dws"])
    data=(*ts,*maps,d["order"],y)
    assert all(x.is_contiguous() for x in data)
    assert [x.dtype for x in data]==[torch.int8,torch.int8,torch.float32,torch.float32,
            torch.int32,torch.int32,torch.int32,torch.int64,torch.bfloat16]
    args=(ct.c_void_p*len(data))(*(v.data_ptr() for v in data))
    ret=square_call()[0](torch.cuda.current_stream().cuda_stream,int(gate),mode,args)
    if ret: raise RuntimeError(f"square launch failed {ret}")
    return y


def chain(d,g,v):
    inv=ops.invert(d["order"])
    h=square(d,True,g,ops.maps(d["counts"]))
    c,s=ops.encode(h)
    y=square(d,False,v,ops.maps(d["counts"]),c,s)
    z=ops.merge(y,d["weights"],inv,d["factor"])
    return c,s,y,z


def trial(paths,report,args,load,oracle,check):
    _,report["so"]=square_call()
    report.update(phase="square",diagnostic=True)
    modes=list(dict.fromkeys([0]+args.square))
    for path in paths:
        d=load(path)
        stats=dict(site=d["call"],gate={},down={},errors={},verified={})
        ref=oracle(d)
        maps=ops.maps(d["counts"])
        pairs=[(0,0)]
        for gate,label in [(True,"gate"),(False,"down")]:
            funs={str(k):lambda k=k:square(d,gate,k,maps,d["mid"],d["scale"]) for k in modes}
            base=funs["0"]()
            if not gate: assert torch.equal(base,d["down"])
            valid={"0":funs["0"]}
            for name,fn in list(funs.items())[1:]:
                got=fn()
                diff=int((got!=base).sum())
                dist=moe_replay.l2(got,base)
                stats["errors"][f"{label}{name}"]=dict(elements=diff,l2=dist)
                print(label,d["call"],name,"diff",diff,"L2",dist,flush=True)
                if not 0<=dist<.01: continue
                valid[name]=fn
                pairs.append((int(name),0) if gate else (0,int(name)))
            data,outs=paired(valid,rounds=args.iterations,burst=args.burst)
            for k,o in outs.items():
                if k!="0" and stats["errors"][f"{label}{k}"]["elements"]!=0: continue
                assert torch.equal(base,o)
            stats[label]=data
            print(label,d["call"],data["median_us"],flush=True)
            del outs,got,base
        call={f"{g}_{v}":lambda g=g,v=v:chain(d,g,v) for g,v in pairs}
        for key,fn in call.items():
            stats["verified"][key]=check(d,ref,fn())
        good={k:f for k,f in call.items() if stats["verified"][k]["ok"]}
        data,outs=paired(good,rounds=args.iterations,burst=args.burst)
        for name,out in outs.items():
            assert check(d,ref,out)==stats["verified"][name]
        stats["chain"]=data
        print("chain",d["call"],data["median_us"],flush=True)
        report["tests"].append(stats)
        del outs,d,ref,call,good
        gc.collect()
        torch.cuda.empty_cache()
        Path("ffn-square.json").write_text(json.dumps(report,allow_nan=False)+"\n")
    report["complete"]=True
    Path("ffn-square.json").write_text(json.dumps(report,allow_nan=False)+"\n")
