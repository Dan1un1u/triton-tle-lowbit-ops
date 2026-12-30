"""M236. Intervene on attainable occupancy, changing only unused dynamic LDS.

The unguarded encoder is a negative control on real in-range rows only. Never
feed it to a candidate. The very same output addresses are used on every
launch to keep the experiment sensitive to workgroup limits, not buffer color.
"""
import ctypes as ct
import json
from pathlib import Path

import torch
from bench_five import paired
from ffn_compiler_ab import code_hash
from ffn_isa import inspect
from ffn_residency import P, Program
from ffn_step_device import coded
from moe_next import binary_id
import ffn_ops as ops


def bind(mod, lds):
    mod.launch(lds)  # records the final driver ceiling with this dynamic LDS
    args=[P(x.data_ptr()) for x in (*mod.inputs,*mod.outputs)]+[P(),P()]
    ptr=(P*len(args))(*(ct.addressof(q) for q in args))
    def invoke():
        assert args  # keep argument slots alive through capture
        mod.call("hipModuleLaunchKernel",mod.fn,mod.n,1,1,mod.threads,1,1,lds,
                 P(torch.cuda.current_stream().cuda_stream),ptr,P())
        return mod.outputs
    return invoke


def verify(fn,d):
    c,s=fn()
    assert torch.equal(c,d["mid"]) and torch.equal(s.view(torch.int32),d["scale"].view(torch.int32))


def study(paths,r,args,load):
    assert args.burst==3 and r["rounds"]>=21
    variants=("encode","biased","guarded")
    lds=(64,8192,9216,10240,12288,16384,20480,32768)
    r.update(stage="M236",diagnostic=True,axes=[variants,lds],
             unguarded=["biased"],shared_addresses=True,burst=args.burst)
    for path in paths:
        d=load(path)
        h=ops.gate(d,ops.maps(d["counts"]))
        peak=h.abs().amax(1).float()
        assert torch.isfinite(peak).all() and not ((peak>0)&(peak<2.**-118)).any()
        ptr={}
        for v in variants:
            verify(lambda:coded(h,"issue" if v=="encode" else v,ptr),d)
        assert set(ptr)==set(variants)
        ids={k:binary_id(v) for k,v in ptr.items()}
        if not r["tests"]:
            r["binaries"]=ids
            r["text"]={k:code_hash(v.asm["hsaco"]) for k,v in ptr.items()}
            r["isa"]={k:inspect(v) for k,v in ptr.items()}
        assert r["binaries"]==ids
        dst=(torch.empty_like(d["mid"]),torch.empty_like(d["scale"]))
        assert all(y.is_contiguous() for y in (h,*dst))
        modules={}
        try:
            for k,v in ptr.items():
                assert v.metadata.shared==64 and v.metadata.num_warps==4 and not v.n_spills
                modules[k]=Program(v,4096,(h,),dst)
            methods={f"{k}_{lim}":bind(modules[k],lim) for lim in lds for k in variants}
            for fn in methods.values():
                dst[0].fill_(-128)
                dst[1].fill_(float("nan"))
                verify(fn,d)
            t,_=paired(methods,rounds=r["rounds"],burst=args.burst)
            for fn in methods.values():
                verify(fn,d)
            ceilings={k:mod.limits for k,mod in modules.items()}
            assert r.setdefault("ceilings",ceilings)==ceilings
            r["tests"].append(dict(site=d["call"],encode=t,timed_output_exact=True,below_range=0))
            print("M236",d["call"],{k:round(t0,2) for k,t0 in t["median_us"].items()},flush=True)
        finally:
            for mod in modules.values():
                mod.close()
    r["verified"]=True
    with Path("ffn-depth.json").open("x") as f:json.dump(r,f,allow_nan=False)
