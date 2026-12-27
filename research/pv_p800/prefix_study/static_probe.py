"""Does changing the C++ constant act like a runtime task count in TLE?"""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import os
import torch
import triton
import triton.language as tl
from triton.experimental import tle
import static_payload
import vector_guard_raw as guard
from cohort_buckets import _vector_kernel
from boundary import configure,prepare,capture
from block_times import replay
from prefix_cost import cells
from guard_probe import test
from region_io import regions


@triton.jit
def order_static(X,F,I):
    tle.raw.call(static_payload.order64,(X,F,I,tl.program_id(0),tl.full((),256,tl.int32)))


@triton.jit
def check_static(M,F,P,W,L:tl.constexpr):
    tle.raw.call(static_payload.check64,(M,F,P,W,tl.full((),L,tl.float32),tl.program_id(0)))


def run(ctx):
    graphs,verify,held,_,_,meta=prepare(ctx,0)
    task=graphs["custom"]
    task.with_host()
    verify()
    ready,_,check,_,_=task.known["launch"].stages
    args=ready()
    check(args)
    make=cells(ready)["make"]
    maxima=cells(make.calibrate)["maxima"]
    assert cells(make)["vector_buckets"]
    forward=make.forward.int().clone()
    inverse=args[3].int().clone()
    assert forward.numel()==inverse.numel()==262144
    env=cells(check)
    mass,upper,parts,flags=(env[k].clone() for k in ("mass_buffer","upper","partial_flags","guard"))
    low=env["low"]
    assert mass.numel()==262144 and upper.numel()==512 and parts.numel()==4096 and flags.numel()==512

    order_args=(maxima,forward,inverse)
    guard_args=(mass,forward,upper,parts,low)
    def order(n):
        if n==0:
            _vector_kernel()[(64,)](*order_args,256,enable_fp_fusion=False)
        elif n==1:
            order_static[(8,)](*order_args,enable_fp_fusion=False)
        else:
            regions[(8,)](*order_args,64,enable_fp_fusion=False)
    def validate(n):
        if n==0:
            guard._kernel()[(64,)](*guard_args,enable_fp_fusion=False)
        elif n==1:
            check_static[(8,)](*guard_args,enable_fp_fusion=False)
        else:
            test[(8,)](*guard_args,64,enable_fp_fusion=False)
        guard._merge_kernel()[(64,)](parts,flags,enable_fp_fusion=False)
    out={}
    for name,fn,tensors in (("order",order,(forward,inverse)),("check",validate,(parts,flags))):
        reference=[t.clone() for t in tensors]
        def compare(g):
            for t in tensors:
                t.fill_(-1)
            g.replay()
            for t,e in zip(tensors,reference):
                assert torch.equal(t,e), (ctx,name,int((t!=e).sum()))
        plans={}
        for i,k in enumerate(("base8","static64","arg64")):
            plans[k]=capture(lambda:fn(i))
            compare(plans[k])
        out[name]=replay(plans)
        for g in plans.values():
            compare(g)
        print("PX_STATIC",ctx,name,{k:round(v["ms"]*1e3,2) for k,v in out[name].items()},flush=True)
    task.with_host()
    verify()
    return dict(timing=out,exact=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args()
    assert __debug__ and not opt.out.exists()
    worker=configure()
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],data={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (8192,16384):
            doc["data"][n]=run(n)
    opt.out.write_text(json.dumps(doc,allow_nan=False)+"\n")
