"""DPP and activation ownership controls over live S296 Decode inputs."""
import ctypes as ct
import json
from pathlib import Path

import torch
from bench_five import paired
from tail_wave import load,launch
from ffn_native import library,sha
from ffn_decode import decode_rows,gate,norm,prepare
from moe_replay import l2


def precomputed(fn,d):
    out=torch.empty_like(d["output"])
    fields=d["gates"],d["codes"],d["scale"],d["dw"],d["dws"],d["ids"],d["prob"],out
    rc=fn(*(v.data_ptr() for v in fields),None,None,d["factor"],13,2,torch.cuda.current_stream().cuda_stream)
    if rc: raise RuntimeError(f"known-code launch failed {rc}")
    return out


def dispatch(original,new,d,mode,check=False,triple=None):
    if mode==13:
        assert not check and triple is None
        return precomputed(new,d)
    a,i,w=triple or (d["gates"],d["ids"],d["prob"])
    pack=(a,d["dw"],d["dws"],i,w,d["factor"])
    return launch(original if mode==31 else new,pack,mode,2,check)


def pytorch(d,components=False):
    # Reference starts at the actual BF16 Gate/Up stream.
    x,y=d["gates"].float().chunk(2,dim=1)
    z=((x*torch.reciprocal(1+torch.exp(-x)))*y).bfloat16().float()
    step=z.abs().amax(1)*(1./127.)
    q=(z/torch.where(step>0,step,1.)[:,None]).round().clamp(-127,127).int()
    ids=d["ids"].long().reshape(-1)
    w=d["dw"].index_select(0,ids)
    # K=768. Even 768 * 128 * 127 < 2^24. Use integer products and sums.
    acc=(w.int()*q[:,None,:]).sum(-1,dtype=torch.int32)
    ws=d["dws"].view(128,-1).index_select(0,ids)
    v=(acc.float()*step[:,None]*ws).bfloat16().float()*d["prob"].view(8,1)
    a,b=(v[0]+v[2])+(v[1]+v[3]),(v[4]+v[6])+(v[5]+v[7])
    ref=((a+b)*d["factor"]).bfloat16().view(1,-1)
    out=ref,q.float()*step[:,None]
    return (*out,v) if components else out


def study(cases,paths,plan,report,args):
    for name,h in plan["decode"].items(): assert sha(Path(name+".so"))==h
    f=prepare()
    old,_=load()
    lib,rev=library("ffn_tail")
    new=lib.ffn_tail
    new.argtypes,new.restype=old.argtypes,old.restype
    rows=decode_rows(cases,paths)
    rec=dict(complete=False,source=report["study"],index=report["index"],bus=report["bus"],
             controls=plan["decode"],alternative=rev,diagnostic=[13],n=len(rows),
             py={},errors={})
    def save(): Path("ffn-tails.json").write_text(json.dumps(rec,allow_nan=False)+"\n")
    errors=[]
    for (layer,i),d in rows.items():
        y,q,s=dispatch(old,new,d,31,True)
        assert torch.equal(y,d["output"])
        d.update(codes=q,scale=s)
        ref,value=pytorch(d)
        errors.append(dict(layer=layer,step=i,l2=l2(y,ref),product_l2=l2(q.float()*s[:,None],value)))
    for key in ("l2","product_l2"):
        r=max(errors,key=lambda v:v[key])
        rec["py"][key]=r
    print("same contract FP32+INT32 reference",rec["py"],flush=True)
    save()
    valid=[31]
    modes=(12,13,18,26,27,28) if args.tail_width else (12,13,14,15,16,17,18)
    if args.tail_width:
        rec["widths"]={12:16,13:16,18:16,26:8,27:12,28:24}
    for m in modes:
        delta=torch.zeros(3,device="cuda",dtype=torch.long)
        for d in rows.values():
            if m==13:
                y=dispatch(old,new,d,m)
            else:
                y,q,s=dispatch(old,new,d,m,True)
                delta[1]+=(q!=d["codes"]).sum()
                delta[2]+=(s.view(torch.int32)!=d["scale"].view(torch.int32)).sum()
                normal=dispatch(old,new,d,m)
                delta[0]+=(normal.view(torch.int16)!=d["output"].view(torch.int16)).sum()
            delta[0]+=(y.view(torch.int16)!=d["output"].view(torch.int16)).sum()
        rec["errors"][m]=delta.tolist()
        if not any(rec["errors"][m]): valid.append(m)
        print("tail",m,rec["errors"][m],flush=True)
        save()
    sub=[rows[j,i] for i in (0,43,86,126) for j in (0,12,24,47)]
    def go(mode,chain):
        def run():
            return tuple(dispatch(old,new,d,mode,triple=gate(d,0,f,norm(d)) if chain else None)
                         for d in sub)
        return run
    for label in ("tail","chain"):
        methods={str(i):go(i,label=="chain") for i in valid if label=="tail" or i!=13}
        dt,observed=paired(methods,rounds=report["rounds"],burst=args.burst)
        for name,result in observed.items():
            assert all(torch.equal(y,d["output"]) for y,d in zip(result,sub,strict=True)),name
        dt["us_per_layer"]={n:t/len(sub) for n,t in dt["median_us"].items()}
        print(label,dt["us_per_layer"],flush=True)
        rec[label]=dt
        save()
    rec.update(complete=True,accepted=max(v["l2"] for v in errors)<.01 and
               max(v["product_l2"] for v in errors)<.01)
    save()
