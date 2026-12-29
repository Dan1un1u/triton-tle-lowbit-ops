"""M69. Keep 16 BF16 normalized rows on chip; separate score tie risk
from pre-normalization, token-code, weight and residual correctness.
"""
import ctypes as ct
import json
from pathlib import Path
import torch
from bench_five import paired
from portable.rmsnorm import rmsnorm_bf16
from ffn_native import library
from ffn_prefill_router import score,select,mismatch,check_route


def inputs(d):
    x,b,g,w=[d[k] for k in ("post_x","post_res","post_gamma","router_w")]
    assert all(t.is_contiguous() and t.is_cuda and t.dtype==torch.bfloat16 for t in (x,b,g,w))
    assert x.shape==b.shape==(8192,2048) and w.shape==(128,2048) and g.shape==(2048,)
    return x,b,g,w


def call(d,mode,fn,check=False):
    x,b,g,w=inputs(d)
    if isinstance(mode,str):
        y,u,(c,s)=rmsnorm_bf16(x,g,1.e-6,residual=b,quantize=True)
        a=score(y,w,mode)
    else:
        u=torch.empty_like(x)
        c=torch.empty_like(x,dtype=torch.int8)
        s=x.new_empty((8192,),dtype=torch.float32)
        a=x.new_empty((8192,128))
        y=torch.empty_like(x) if mode in (0,1,5) else x[:0]
        if check:
            s.fill_(float("nan"))
            c.fill_(-128)
            for value in (a,u,y): value.fill_(float("nan"))
        ptr=(ct.c_void_p*9)(*(t.data_ptr() for t in (x,b,g,w,u,c,s,a,y)))
        code=fn(torch.cuda.current_stream().cuda_stream,mode,ptr)
        if code: raise RuntimeError((mode,code))
        if mode in (0,5): a=score(y,w,"base")
    if check: return u,c,s,a,y
    return u,c,s,*select(a)


def study(paths,r,args,load):
    r.update(diagnostic=True,meaning="Real sum operands through FP32 residual RMSNorm, BF16 score, TopK, INT8 codes and scale.")
    lib,r["libraries"]["ffn_post"]=library("ffn_post")
    f=lib.ffn_post
    f.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_void_p)]
    f.restype=ct.c_int
    modes=dict(base="base",r32="m32k64",r64="m64",norm_only=0,local8=2,local16=3,local4=4)
    for path in paths:
        d=load(path)
        original=(d["post_x"].float()+d["post_res"].float()).bfloat16()
        if "skip" in d: assert not mismatch(original,d["skip"])
        ref=[original,d["x"],d["xs"].reshape(-1),d["weights"],d["ids"]]
        row=dict(site=d["call"],checks={})
        bench={}
        for name,k in [*modes.items(),("observed",1),("old_rsq",5)]:
            u,c,s,a,y=call(d,k,f,True)
            rejected={label:int((~torch.isfinite(t)).sum()) for label,t in
                      zip(("residual","norm","scale","logits"),(u,y,s,a))}
            rejected["codes"]=int((c==-128).sum())
            if any(rejected.values()):
                assert isinstance(k,int)
                rejected["rows"]=[int((~torch.isfinite(t)).view(8192,-1).any(1).sum()) if t.numel() else 0
                                  for t in (u,y,s,a)]
                rejected["residual_diff"]=mismatch(u,original)
                q=dict(exact=False,invalid=rejected)
                row["checks"][name]=q
                print("M69 rejected",d["call"],name,q,flush=True)
                del u,c,s,a,y
                continue
            q=check_route(a,d)
            q.update(residual=mismatch(u,original),codes=mismatch(c,ref[1]),scale=mismatch(s,ref[2]),
                     norm=mismatch(y,d["gate_input"]) if y.numel() else None)
            q["exact"]=q["exact"] and not any(q[j] for j in ("residual","codes","scale","norm"))
            row["checks"][name]=q
            if name=="base": assert q["exact"],q
            print("M69",d["call"],name,q,flush=True)
            if name not in ("observed","old_rsq"): bench[name]=lambda v=k:call(d,v,f)
            del u,c,s,a,y
        tr,raw=paired(bench,rounds=r["rounds"],burst=args.burst)
        for k,items in raw.items():
            observed=[mismatch(x,y) for x,y in zip(items,ref,strict=True)]
            assert observed==[row["checks"][k][name] for name in ("residual","codes","scale","weights","experts")],(k,observed)
        row["post_to_topk"]=tr
        r["tests"].append(row)
        print("M69 latencies",d["call"],tr["median_us"],flush=True)
        del d,raw,items,original,ref
    r["verified"]=True
    r["eligible"]=[k for k in modes if all(t["checks"][k]["exact"] for t in r["tests"])]
    Path("ffn-post.json").write_text(json.dumps(r,allow_nan=False)+"\n")
