"""Full-row direct INT8 probes. No change to model dispatch until qualification."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path

import torch
import triton
from bench_five import paired
import ffn_ops as ops
from ffn_native import library
import moe_next


@lru_cache(maxsize=1)
def kernel():
    lib,sig=library("ffn_coop")
    fn=lib.ffn_whole
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_void_p)]
    fn.restype=ct.c_int
    return fn,sig


def direct(d,mode):
    if mode==0:
        return ops.encode(ops.gate(d,ops.maps(d["counts"])))
    m=mode%1000
    n=triton.cdiv(65536,m)+127
    end,tiles=ops.expert.expert_row_tiles(d["counts"],block_m=m)
    owner=d["counts"].new_empty((n,))
    ops.expert._tile_experts[(triton.cdiv(n,16),)](tiles,owner,n,128,num_warps=4)
    c=torch.empty_like(d["mid"])
    s=torch.empty_like(d["scale"])
    tensors=[d[k] for k in ("x","w","xs","ws")]+[end,tiles,owner,d["order"],c,s]
    assert all(t.is_contiguous() for t in tensors)
    args=(ct.c_void_p*10)(*(t.data_ptr() for t in tensors))
    ret=kernel()[0](torch.cuda.current_stream().cuda_stream,mode,args)
    if ret: raise RuntimeError(f"cooperative launch failed {ret}")
    return c,s


def run(d,mode):
    inv=ops.invert(d["order"])
    c,s=direct(d,mode)
    y=ops.down(c,s,d["dw"],d["dws"],ops.maps(d["counts"]))
    z=ops.merge(y,d["weights"],inv,d["factor"])
    return c,s,y,z


def trial(paths,report,args,load,oracle,check):
    report.update(library=kernel()[1],diagnostic=True)
    modes={"s296":0,"whole32":32,"reg32":1032,"lds32":5032,
           "reg64":1064,"lds1_64":2064,"lds2_64":3064}
    for path in paths:
        d=load(path)
        ref=oracle(d)
        raw={key:run(d,mode) for key,mode in modes.items()}
        comp={key:check(d,ref,v) for key,v in raw.items()}
        print("results",d["call"],{k:(v["code_diff"],v["scale_diff"],v["output_l2"]) for k,v in comp.items()},flush=True)
        assert comp["s296"]["ok"] and comp["s296"]["exact"]
        del raw,ref
        passed={k:v for k,v in modes.items() if comp[k]["ok"]}
        part,_=paired({k:lambda v=v:direct(d,v) for k,v in passed.items()},rounds=report["rounds"],burst=args.burst)
        full,outputs=paired({k:lambda v=v:run(d,v) for k,v in passed.items()},rounds=report["rounds"],burst=args.burst)
        for k,o in outputs.items():
            if comp[k]["exact"]: assert torch.equal(o[-1],d["out"])
        print("gate",part["median_us"],"chain",full["median_us"],flush=True)
        report["tests"].append(dict(site=d["call"],checks=comp,gate=part,chain=full))
        del d,outputs
        Path("ffn-coop.json").write_text(json.dumps(report,allow_nan=False)+"\n")
    report["complete"]=True
    Path("ffn-coop.json").write_text(json.dumps(report,allow_nan=False)+"\n")
