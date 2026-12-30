"""M212. Local register reuse vs cost of changing global reader ownership."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path

import torch

from bench_five import paired
from ffn_candidate import mapped, project, restore
from ffn_dw_live import pack_checked
from ffn_native import bucket,library
from ffn_pitch_live import prepare
from ffn_self_read_check import CASES,PANELS,emitted
import ffn_ops as ops
from moe_next import binary_id


@lru_cache(maxsize=1)
def bind(stem):
    h,digest=library(stem)
    fn=h.self_read
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_void_p),ct.POINTER(ct.c_int)]
    fn.restype=ct.c_int
    return fn,digest


def launch(inputs,packet,key,poison=False,query=False):
    lane=key in PANELS
    fn,_=bind("ffn_lane_store" if lane else "ffn_self_read")
    y=inputs["x"].new_empty((65536,768),dtype=torch.bfloat16)
    if poison: y.fill_(float("nan"))
    args=[inputs[k] for k in ("x","w","xs","ws")]+[packet,inputs["order"],y]
    assert args[0].stride()==(2112,1) and all(a.is_contiguous() for a in args[1:])
    assert [a.dtype for a in args]==[torch.int8,torch.int8,torch.float32,torch.float32,
                                      torch.int32,torch.int64,torch.bfloat16]
    argv=(ct.c_void_p*7)(*(x.data_ptr() for x in args))
    occupancy=ct.c_int()
    ret=fn(torch.cuda.current_stream().cuda_stream,list(PANELS if lane else CASES).index(key),argv,
           ct.byref(occupancy) if query else None)
    if ret: raise RuntimeError((key,ret))
    if query:
        assert occupancy.value>0
        return occupancy.value
    return y


def study(paths,report,args,load,oracle,check):
    assert args.burst==3
    k0="p_u1"
    lane=args.lane_store
    family=PANELS if lane else CASES
    keys=("p_top8","p_issue",*family)
    stem="ffn_lane_store" if lane else "ffn_self_read"
    report.update(stage="M213" if lane else "M212",diagnostic=True,paired_windows=["gate_product","from_topk"])
    _,report["library"]=bind(stem)
    report["build"]=json.loads(Path(stem+"-build.json").read_bytes())
    assert report["library"]==report["build"]["binary"]
    report["isa"]=emitted(Path(stem+".s").read_text(),lane)
    if lane:report["packing"]=[]
    for path in paths:
        d=load(path)
        a=prepare(d,k0,{})
        a["dw"]=pack_checked(d["dw"],60)
        ref=oracle(d)
        seq=mapped(ops.maps(d["counts"]),k0)
        packet=seq[2]
        h0=ops.gate(d,ops.maps(d["counts"]))
        assert torch.isfinite(h0).all()
        row=dict(site=d["call"],checks={})
        packed=None
        if lane:
            # Within each original 16x64 tile, reverse three 2-bit
            # subfields of its vector index. No column or K moves to a
            # different tile. The inverse is the same permutation.
            def flip(w):
                assert w.is_contiguous() and w.numel()==128*1536*2048 and w.dtype==torch.int8
                return w.view(-1,4,4,4,16).transpose(1,3).contiguous().view_as(w)
            start,stop=[torch.cuda.Event(enable_timing=True)for _ in range(2)]
            start.record()
            packed=flip(a["w"])
            stop.record()
            stop.synchronize()
            assert torch.equal(flip(packed),a["w"])
            report["packing"].append(dict(site=d["call"],ms=start.elapsed_time(stop),
                                            extra_bytes=packed.numel(),verified=True))
        def gate(key,data,pack,stamp=None,poison=False):
            if key in family:
                if lane and PANELS[key][0]&2: data=dict(data,w=packed)
                return launch(data,pack,key,poison)
            return project(data,(None,None,pack),key,stamp)

        def verify(h):
            diff=int((h.view(torch.int16)!=h0.view(torch.int16)).sum())
            assert not diff,(path.stem,key,diff)

        for key in keys:
            if key in family and not report["tests"]:
                report["isa"][key]["blocks_per_cu"]=launch(a,packet,key,query=True)
            ptr={}
            h=gate(key,a,packet,ptr,True)
            verify(h)
            c,s=ops.encode(h,ptr)
            y=restore(c,s,a["dw"],a["dws"],seq,k0,ptr)
            z=ops.merge(y,d["weights"],d["inverse"],d["factor"])
            err=check(d,ref,(c,s,y,z))
            err.update(gate_bits=h.numel())
            assert err["exact"] and err["ok"]
            assert torch.equal(s.view(torch.int32),d["scale"].reshape(-1).view(torch.int32))
            assert torch.equal(y.view(torch.int16),d["down"].view(torch.int16))
            assert torch.equal(z.view(torch.int16),d["out"].view(torch.int16))
            row["checks"][key]=err
            hashes={k:binary_id(v) for k,v in ptr.items()}
            assert report["binaries"].setdefault(key,hashes)==hashes
            if key=="p_issue":
                assert report.setdefault("gate_issue",ptr["gate"].issue_record)==ptr["gate"].issue_record
            del ptr,h,c,s,y,z
        from ffn_issue_live import validate
        validate(report["gate_issue"],report["binaries"])

        def whole(key):
            order,_,inv,_,_,pack=bucket(d["ids"],2)
            c,s=ops.encode(gate(key,dict(a,order=order),pack))
            y=restore(c,s,a["dw"],a["dws"],(None,None,pack),k0)
            return ops.merge(y,d["weights"],inv,d["factor"])

        for tag,fn in (("gate_product",lambda key:gate(key,a,packet)),("from_topk",whole)):
            rec,out=paired({k:lambda k=k:fn(k) for k in keys},rounds=report["rounds"],burst=args.burst)
            for key,value in out.items():
                if tag=="gate_product": verify(value)
                else: assert torch.equal(value.view(torch.int16),d["out"].view(torch.int16))
            row[tag]=rec
            print("M212",row["site"],tag,rec["median_us"],flush=True)
            del out,value
        row["timed_output_exact"]=True
        report["tests"].append(row)
        del d,a,h0,ref,packed
    report["verified"]=True
    with Path(stem.replace("_","-")+".json").open("x") as f:
        json.dump(report,f,allow_nan=False)
