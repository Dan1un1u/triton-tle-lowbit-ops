"""Real S296 graph replay inputs. Measure independent and dependent Decode intervals."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path

import torch
from bench_five import paired
import norm_router
from rank_gate_replay import prepare,fused
from tail_wave import load as load_tail, launch as tail
from ffn_native import library,sha


@lru_cache(maxsize=1)
def candidate():
    lib,sig=library("ffn_rank")
    fn=lib.ffn_rank
    fn.argtypes=[ct.c_void_p]*8+[ct.c_int]*3+[ct.c_void_p]
    fn.restype=ct.c_int
    return fn,sig


def decode_rows(cases,paths):
    data=torch.load(cases/"decode.pt",map_location="cpu",weights_only=True)
    assert sorted(data)==[0,12,24,47]
    rows={}
    for layer,path in zip(sorted(data),paths,strict=True):
        f=torch.load(path,map_location="cpu",weights_only=True)
        assert f["call"]%48==layer
        d={k:f[k].cuda() for k in ("w","ws","dw","dws","router_w")}
        f0=f["factor"]
        del f
        q={k:v.cuda() for k,v in data[layer].items()}
        d.update(factor=f0,gamma=q.pop("gamma"))
        assert all(len(z)==127 for z in q.values())
        for step in range(127):
            rows[layer,step]=dict(**d,**{k:(v[step:step+1] if k in ("logits","norm_x","residual","output")
                                             else v[step]) for k,v in q.items()})
    return rows


def norm(d):
    return norm_router.one(d["norm_x"],d["residual"],d["gamma"],d["router_w"],1,True)[2:]


def gate(d,mode,fn,x=None):
    c,s,z=x if x is not None else (d["x"],d["xs"],d["logits"])
    if mode==1:
        i,w=d["ids"],d["prob"]
    else:
        i,w=torch.empty_like(d["ids"]),torch.empty_like(d["prob"])
    y=torch.empty_like(d["gates"])
    fused(fn,mode or 7,c,d["w"],s,d["ws"],z,i,w,y)
    return y,i,w


def down(d,original,inp=None):
    y,i,w=inp if inp is not None else (d["gates"],d["ids"],d["prob"])
    return tail(original,(y,d["dw"],d["dws"],i,w,d["factor"]),31,2)


def study(cases,paths,plan,report,args):
    for name,h in plan["decode"].items(): assert sha(Path(name+".so"))==h
    f=prepare()
    post,lib=load_tail()
    assert lib==plan["decode"]["down_tail"]
    alt,revision=candidate()
    rows=decode_rows(cases,paths)
    stats=dict(complete=False,ref=report["ref"],commit=report["study"],bus=report["bus"],
               capture=report["index"],control=plan["decode"],library=revision,checks={},
               diagnostic_only=["1"],layers=[0,12,24,47],steps=127)
    def save():
        Path("ffn-decode.json").write_text(json.dumps(stats,allow_nan=False)+"\n")
    for d in rows.values():
        assert torch.equal(down(d,post),d["output"])
        for actual,expected in zip(norm(d),(d["x"][:1],d["xs"][:1],d["logits"])):
            assert torch.equal(actual,expected),("input",actual.shape,expected.shape)
    valid={}
    for mode in ([0,3,6,7,8,9,10,11] if args.rank_schedule else range(6)):
        g=f if mode==0 else alt
        tally=torch.zeros(3,dtype=torch.int64,device="cuda")
        for d in rows.values():
            v=gate(d,mode,g)
            for j,(obs,ref) in enumerate(zip(v,(d["gates"],d["ids"],d["prob"]))):
                tally[j]+=(obs!=ref).sum()
        mismatch=tally.tolist()
        stats["checks"][str(mode)]=dict(count=len(rows),mismatch=mismatch)
        if not any(mismatch): valid[str(mode)]=g
        print("decode correctness",mode,len(rows),mismatch,flush=True)
        if not mode: assert not any(mismatch)
        save()
    # Use 16 independent real sites in time trials, rotating weights and inputs.
    sub=[rows[l,i] for i in (0,43,86,126) for l in stats["layers"]]
    stats.update(batch=len(sub),steps_timed=[0,43,86,126])
    def run(name,part):
        def replay():
            out=[]
            for d in sub:
                if part=="norm":
                    out.extend(norm(d))
                elif part=="tail":
                    out.append(down(d,post))
                elif part=="gate":
                    out.extend(gate(d,int(name),valid[name]))
                else:
                    triple=gate(d,int(name),valid[name],norm(d))
                    out.append(down(d,post,triple))
            return tuple(out)
        return replay
    for k in ("parts","gate","chain"):
        if k=="parts": methods={s:run("0",s) for s in ("norm","tail")}
        else: methods={s:run(s,k) for s in valid}
        rec,ys=paired(methods,rounds=report["rounds"],burst=args.burst)
        if k=="chain":
            for values in ys.values():
                assert all(torch.equal(y,d["output"]) for y,d in zip(values,sub,strict=True))
        rec["us_per_layer"]={n:x/len(sub) for n,x in rec["median_us"].items()}
        stats[k]=rec
        print(k,rec["us_per_layer"],flush=True)
        save()
    stats["complete"]=True
    save()
