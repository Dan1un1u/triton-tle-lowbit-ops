"""M30. Compare register-private W and register-private X on the same routed rows."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import torch

import ffn_candidate as variants
import ffn_ops as ops
from ffn_native import library
from bench_five import paired
import moe_replay
from moe_next import binary_id


@lru_cache(maxsize=None)
def get(name="ffn_side"):
    lib,digest=library(name)
    f=getattr(lib,name)
    f.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_void_p)]
    f.restype=ct.c_int
    return f,digest


def native(d,gate,key,maps,c,s,poison=False):
    name,_,mode=key.partition("_")
    if not mode:
        if gate: return variants.project(d,maps,name)
        return variants.restore(c,s,d["dw"],d["dws"],maps,name)
    x,w,sx,sw=(d["x"],d["w"],d["xs"],d["ws"]) if gate else (c,d["dw"],s,d["dws"])
    y=torch.empty((65536,768 if gate else 2048),dtype=torch.bfloat16,device=x.device)
    if poison: y.fill_(float("nan"))
    args=(x,w,sx,sw,maps[2],d["order"],y)
    assert all(z.is_contiguous() for z in args)
    assert [z.dtype for z in args]==[torch.int8,torch.int8,torch.float32,torch.float32,
                                    torch.int32,torch.int64,torch.bfloat16]
    data=(ct.c_void_p*len(args))(*(z.data_ptr() for z in args))
    rc=get("ffn_"+name)[0](torch.cuda.current_stream().cuda_stream,int(gate),int(mode),data)
    if rc: raise RuntimeError(f"projection {key} failed {rc}")
    return y


def route(d,gk,dk):
    from ffn_native import bucket
    order,counts,inv,*meta=bucket(d["ids"],2)
    h=native(dict(d,order=order),True,gk,meta,None,None)
    c,s=ops.encode(h)
    y=native(d,False,dk,meta,c,s)
    z=ops.merge(y,d["weights"],inv,d["factor"])
    return c,s,y,z


def trial(paths,r,args,load,oracle,check):
    assert "px27" in r["arms"]
    keys=["px27",*args.side]
    assert len(set(keys))==len(keys)
    r.update(phase="one_operand_direct",diagnostic=True)
    gate_only=any(k.startswith(("ingress_","lead_","mirror_")) for k in keys)
    down_only=any(k.startswith("emit_") for k in keys)
    assert not (down_only and gate_only)
    if gate_only or down_only or any(k.startswith("direct_") for k in keys):
        from ffn_stripe import study
        proof=dict(libraries={},bus=r["bus"],study=r["study"])
        study(proof)
        assert proof["verified"] and all("lane" in proof["maps"][k]["maps"] for k in (22,24,32,34)),proof
        r.update(phase="buffer_to_lds",precheck=proof)
    if gate_only:
        assert "joint49" in keys and "joint49" in r["arms"]
        r.update(phase="direct_gate_with_short_rows",down="joint49")
    if down_only:
        assert "joint49" in keys and "tier61" in r["arms"]
        r.update(phase="direct_down_with_short_rows",gate="tier61")
    for n in keys[1:]:
        name,sep,mode=n.partition("_")
        if sep:
            allowed=dict(side=8,ring=6,direct=6,ingress=22,lead=8,emit=8,mirror=8)
            assert name in allowed and mode.isdigit() and 1<=int(mode)<=allowed[name]
            r["libraries"][name]=get("ffn_"+name)[1]
        else: assert name in ("p27","pr27","seed45p","joint49","wide61","pipe61","tier61")
    def save(): Path("ffn-side.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    for path in paths:
        d=load(path)
        row=dict(site=d["call"],errors={},verified={})
        reg=ops.maps(d["counts"])
        maps=variants.mapped(reg,"px27")
        truth=oracle(d)
        first="tier61" if down_only else "px27"
        pair=[(first,"joint49" if gate_only else "px27")]
        for gate,label in ((True,"gate"),(False,"down")):
            if (gate_only and not gate) or (down_only and gate): continue
            control={}
            expected=ops.gate(d,reg,control) if gate else ops.down(
                d["mid"],d["scale"],d["dw"],d["dws"],reg,control)
            assert binary_id(control[label])==r["reference"][label]
            if gate: variants.project(d,maps,"px27",control)
            else: variants.restore(d["mid"],d["scale"],d["dw"],d["dws"],maps,"px27",control)
            stamp=binary_id(control[label])
            assert r["binaries"].setdefault(label,stamp)==stamp
            call={}
            for key in keys:
                if "_" in key:
                    probe=native(d,gate,key,maps,d["mid"],d["scale"],poison=True)
                    assert torch.isfinite(probe).all(),("partial write",label,key)
                    assert torch.equal(probe.view(torch.int16),expected.view(torch.int16)),(
                        "bit mismatch",key,label,int((probe.view(torch.int16)!=expected.view(torch.int16)).sum()))
                    del probe
                def run(k=key):
                    return native(d,gate,k,maps,d["mid"],d["scale"])
                actual=run()
                diff=int((actual.view(torch.int16)!=expected.view(torch.int16)).sum())
                err=moe_replay.l2(actual,expected)
                row["errors"][label+"_"+key]=dict(elements=diff,l2=err)
                print(d["call"],label,key,diff,err,flush=True)
                if key=="px27": assert diff==0
                if err<.01:
                    call[key]=run
                    if diff==0 and key!="px27":
                        pair.append((key,"joint49" if gate_only else "px27") if gate else (first,key))
                del actual
            timing,outs=paired(call,rounds=r["rounds"],burst=args.burst)
            for key,actual in outs.items():
                assert int((actual.view(torch.int16)!=expected.view(torch.int16)).sum())==row[
                            "errors"][label+"_"+key]["elements"]
            row[label]=timing
            print(label,d["call"],timing["median_us"],flush=True)
            del outs,actual,expected
        call={g+"-"+v:lambda g=g,v=v:route(d,g,v) for g,v in pair}
        for key,run in call.items():
            val=run()
            proof=check(d,truth,val)
            assert proof["ok"] and proof["exact"]
            row["verified"][key]=proof
            del val
        row["from_topk"],outs=paired(call,rounds=r["rounds"],burst=args.burst)
        for key,result in outs.items():
            assert check(d,truth,result)==row["verified"][key]
        print("route",d["call"],row["from_topk"]["median_us"],flush=True)
        r["tests"].append(row)
        save()
        del outs,result,truth,d
    r["verified"]=True
    save()
