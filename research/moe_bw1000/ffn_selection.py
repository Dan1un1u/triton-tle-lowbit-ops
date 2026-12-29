"""M141. All eight exact scores, deterministic expert order, and stable scatter."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import json

import torch
from ffn_native import bucket,library
from ffn_prefill_router import select,mismatch
from bench_five import paired


@lru_cache(maxsize=1)
def built():
    lib,code=library("ffn_top8")
    fn=lib.ffn_select8
    fn.argtypes=[ct.c_void_p]*11+[ct.c_int]
    fn.restype=ct.c_int
    return fn,code


def execute(x,k,all_maps):
    assert x.shape==(8192,128) and x.dtype==torch.bfloat16 and x.is_contiguous()
    if k<0:
        w,i=select(x)
        return (w,i,*bucket(i,2)) if all_maps else (w,i)
    fn,_=built()
    assert 0<=k<12 and (k<8 or all_maps)
    ids=x.new_empty((8192,8),dtype=torch.int32)
    mass=x.new_empty((8192,8),dtype=torch.float32)
    args=[torch.cuda.current_stream().cuda_stream,x.data_ptr(),mass.data_ptr(),ids.data_ptr()]
    if k>=8:
        arena=ids.new_empty((81920,))
        counts,ends,tiles=ids.new_empty((3,128)).unbind()
        owners=ids.new_empty((639,))
        order=ids.new_empty((65536,),dtype=torch.int64)
        inverse=ids.new_empty((65536,))
        args.extend(a.data_ptr() for a in (arena,counts,ends,tiles,owners,order,inverse))
    else:
        args+=[None]*7
    status=fn(*args,k)
    if status: raise RuntimeError("select8 launch",status)
    if k>=8:
        return mass,ids,order,counts,inverse,ends,tiles,owners
    return (mass,ids,*bucket(ids,2)) if all_maps else (mass,ids)


def differences(a,b):
    out=[]
    for x,y in zip(a,b,strict=True):
        assert x.shape==y.shape and x.dtype==y.dtype
        out.append(mismatch(x,y) if x.is_floating_point() else int((x!=y).sum()))
    return out


def study(paths,r,args,load):
    _,r["select_binary"]=built()
    r.update(control="aiter",grid={},tests=[],verified=False)
    def save():
        Path("ffn-top8.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    def check(x,label):
        assert bool(torch.isfinite(x).all())
        ref=execute(x,-1,True)
        errors=r["grid"][label]={}
        for k in range(12):
            v=execute(x,k,True)
            errors[k]=dict(diff=differences(v,ref),max_abs=float((v[0]-ref[0]).abs().amax()))
        save()
        print(label,"mass and id",[(k,z["diff"][:2]) for k,z in errors.items()],flush=True)
        return ref
    # Include repeated logits, signed zeros and sharp but finite rows.
    q=torch.arange(8192*128,device="cuda",dtype=torch.int32).reshape(8192,128)
    table=((q%127)-63).to(torch.bfloat16)
    table[0::4]=0.
    table[0::4,1::2]=-0.
    table[1::4]=(table[1::4]%7)
    table[2::4]=table[2::4]*8
    table[3::4]=table[3::4]*(1./32.)
    check(table,"edge")
    del q,table
    for path in paths:
        d=load(path)
        z=check(d["logits"],str(d["call"]))
        assert not any(differences(z[:2],(d["weights"],d["ids"])))
        assert torch.equal(z[2],d["order"]) and torch.equal(z[4],d["inverse"])
        del z,d
    good=[k for k in range(12) if all(not any(t[k]["diff"]) for t in r["grid"].values())]
    r["exact"]=good
    # Keep diagnostics for mismatch; only exact methods are timed against AITER.
    if not good:
        save()
        return
    for path in paths:
        d=load(path)
        x=d["logits"]
        rec=dict(site=d["call"],checks={})
        for key,both in (("top8",False),("to_packet",True)):
            options=[-1]+[k for k in good if both or k<8]
            if len(options)<2: continue
            functions={str(k) if k>=0 else "aiter":lambda i=k:execute(x,i,both)
                       for k in options}
            t,outputs=paired(functions,rounds=r["rounds"],burst=args.burst)
            assert all(not any(differences(v,outputs["aiter"])) for v in outputs.values())
            rec[key]=t
            print("M141",rec["site"],key,t["median_us"],flush=True)
        r["tests"].append(rec)
        del d,x
    r["verified"]=True
    save()
