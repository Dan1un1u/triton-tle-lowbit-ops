"""M187. Communication-free row scale, all six phases in one owner.
Only run the actual projections that compiled without register spill.
"""
import ctypes as ct
import json
from pathlib import Path
import time

import torch
from bench_five import paired
import ffn_ops as ops
from ffn_candidate import mapped,project,restore
from ffn_dw_live import pack_checked
from ffn_pitch_live import prepare
from ffn_native import library
from ffn_prefill_router import mismatch
from moe_next import binary_id

BASE="p_u1"
MODES={kind+suffix:i+offset
       for offset,suffix in [(0,""),(3,"_lane")]
       for i,kind in enumerate(("hold4","hold2","hold3_x"))}


def panel(w):
    assert w.is_contiguous() and w.numel()==128*1536*2048 and w.dtype==torch.int8
    index=torch.arange(64,device=w.device)
    tab=((index%4)*4+index%16//4)*4+index//16
    assert tab.sort().values.equal(index)
    rows=w.view(-1,64,16)
    t=time.perf_counter()
    altered=rows.index_select(1,tab)
    torch.cuda.synchronize()
    spent=time.perf_counter()-t
    assert altered.index_select(1,tab.argsort()).equal(rows)
    return altered,spent


def open_kernel(report):
    name="ffn_sixparts"
    lib,sig=library(name)
    f=getattr(lib,name)
    f.argtypes=[ct.c_void_p]*10+[ct.c_int,ct.c_void_p]
    f.restype=ct.c_int
    report["libraries"][name]=sig
    report["build"]=json.loads(Path(name+"-build.json").read_bytes())
    report["resources"]={}
    for key,which in MODES.items():
        out=(ct.c_int*5)()
        rc=f(*([None]*10),which,out)
        if rc: raise RuntimeError(("HIP attributes",rc))
        rec=dict(zip(("registers","lds","local","max_threads","max_groups"),list(out),strict=True))
        report["resources"][key]=rec
        print("M187",key,rec,flush=True)
        assert rec["max_threads"]>=512 and rec["max_groups"]>=1 and rec["local"]==0
    return f


def one(d,report,args,oracle,check,f):
    ref=oracle(d)
    handles={}
    a=prepare(d,BASE,handles)
    k=mapped(ops.maps(d["counts"]),BASE)
    packed=pack_checked(d["dw"],60)
    alt,offline=panel(d["w"])
    product=project(a,k,BASE,handles)
    original=ops.encode(product,handles)
    assert torch.equal(original[0],d["mid"]) and torch.equal(original[1],d["scale"])
    assert a["x"].stride()==(2112,1) and a["order"].dtype==torch.int64
    assert a["w"].is_contiguous() and a["ws"].is_contiguous() and a["ws"].dtype==torch.float32
    assert all(v.is_contiguous() for v in (a["xs"],k[2],a["order"]))
    assert k[2].numel()==639 and k[2].dtype==torch.int32
    rec=dict(site=d["call"],checks={},lane_pack_s=offline,lane_extra_bytes=alt.numel(),
             ctas=int(((d["counts"].long()+63)//64).sum()))
    rec.update(raw_weight_read=rec["ctas"]*1536*2048)
    report["tests"].append(rec)
    def front(name,probe=None):
        if name==BASE: return ops.encode(project(a,k,BASE))
        mode=MODES[name]
        w=alt if mode>=3 else a["w"]
        c=torch.empty_like(d["mid"])
        s=torch.empty_like(d["scale"])
        tensors=(a["x"],w,a["xs"],a["ws"],k[2],a["order"],c,s)
        rc=f(torch.cuda.current_stream().cuda_stream,*(z.data_ptr() for z in tensors),
             None if probe is None else probe.data_ptr(),mode,None)
        if rc: raise RuntimeError(("row owner",name,rc))
        return c,s
    def finish(cs,stamp=None):
        c,s=cs
        y=restore(c,s,packed,d["dws"],k,BASE,stamp)
        z=ops.merge(y,d["weights"],d["inverse"],d["factor"],stamp)
        return c,s,y,z
    good=[]
    for key in [BASE,*MODES]:
        probe=None if key==BASE else torch.full_like(product,float("nan"))
        logged=front(key,probe)
        plain=front(key)
        score=check(d,ref,finish(plain,handles if key==BASE else None))
        score["intermediate_diff"]=int(mismatch(probe,product)) if probe is not None else 0
        score["probe_diff"]=[int(mismatch(x,y)) for x,y in zip(logged,plain)]
        score["ok"] &= score["exact"] and not score["intermediate_diff"] and not any(score["probe_diff"])
        rec["checks"][key]=score
        if score["ok"]: good.append(key)
        else: print("excluded",key,score,flush=True)
    assert good and good[0]==BASE
    for title,fn in (("gate_encode",front),("gate_to_merge",lambda key:finish(front(key))[-1])):
        t,out=paired({key:lambda key=key:fn(key) for key in good},rounds=report["rounds"],burst=args.burst)
        for z in out.values():
            if title=="gate_encode":
                assert all(torch.equal(a,b) for a,b in zip(z,original,strict=True))
            else: assert torch.equal(z,d["out"])
        rec[title]=t
        print("M187",rec["site"],title,t["median_us"],flush=True)
        del out
    for key,h in handles.items():
        if hasattr(h,"asm"):
            sig=binary_id(h)
            assert report["binaries"].setdefault(key,sig)==sig
    return len(good)==1+len(MODES)


def study(paths,report,args,load,oracle,check):
    assert 0<args.burst<=4
    report.update(diagnostic=True,packet_size=128,row_group=64,control=BASE,
                  rewrites_per_issuer=6,modes=MODES,verified=False)
    f=open_kernel(report)
    passed=[]
    output=Path("ffn-fullrows.json")
    for path in paths:
        passed.append(one(load(path),report,args,oracle,check,f))
        output.write_text(json.dumps(report,allow_nan=False)+"\n")
    report["verified"]=len(passed)==4 and all(passed)
    output.write_text(json.dumps(report,allow_nan=False)+"\n")
    assert report["verified"]
