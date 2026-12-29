"""M28. Same 2048-term Norm and Router dot trees, independent timing and real consumers."""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl
import norm_router
from ffn_round import _bf
from ffn_isa import inspect
from ffn_native import sha
from ffn_decode import decode_rows,gate,down,prepare,load_tail
from bench_five import paired


@triton.jit
def _route_norm_m28(X,R,Gamma,W,Y,Updated,Code,Scale,Logit,EARLY:tl.constexpr,
                    FAST:tl.constexpr,SHARED:tl.constexpr,WEIGHT_FIRST:tl.constexpr):
    pid=tl.program_id(0)
    i=tl.arange(0,2048)
    col=pid if SHARED else tl.maximum(pid-1,0)
    if WEIGHT_FIRST:
        w=tl.load(W+col*2048+i)
    y=tl.load(X+i).to(tl.float32)+tl.load(R+i).to(tl.float32)
    g=tl.load(Gamma+i).to(tl.float32)
    if EARLY and not WEIGHT_FIRST:
        w=tl.load(W+col*2048+i)
    inv=tl.rsqrt(tl.sum(y*y,0)*(1./2048)+1.e-6)
    u=_bf(y*inv,FAST)
    bf=_bf(u.to(tl.float32)*g,FAST)
    f=bf.to(tl.float32)
    if pid==0:
        tl.store(Updated+i,_bf(y,FAST))
        tl.store(Y+i,bf)
        a=tl.max(tl.abs(f),0)
        ratio=f*(127./tl.where(a>0.,a,1.))
        ratio=tl.maximum(-127.,tl.minimum(127.,ratio))
        c=((ratio+12582912.).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)
        tl.store(Code+i,c)
        tl.store(Scale,a*(1./127.))
    if (pid>0) | SHARED:
        if not EARLY:
            w=tl.load(W+col*2048+i)
        tl.store(Logit+col,_bf(tl.sum(w.to(tl.float32)*f,0),FAST))


# Only 4 waves are considered for the exact route. Changing the reduction
# association can change the top-eight set even with a tiny global L2.
OPTIONS={
 "same":(False,False,False,False),
 "finite":(False,True,False,False),
 "early":(True,False,False,False),
 "early_finite":(True,True,False,False),
 "weight_first":(True,True,False,True),
 "shared":(True,True,True,False),
}


def launch(x,r,g,w,mode,meta=None,stamp=None):
    if mode=="s296" and stamp is None:
        return norm_router.one(x,r,g,w,1,True,meta)
    y,u=torch.empty_like(x),torch.empty_like(x)
    c=torch.empty_like(x,dtype=torch.int8)
    s=torch.empty(1,dtype=torch.float32,device=x.device)
    logits=torch.empty((1,128),dtype=torch.bfloat16,device=x.device)
    params=x,r,g,w,y,u,c,s,logits
    if mode=="s296":
        handle=norm_router._route_norm[(129,)](*params,1,True,num_warps=4,enable_fp_fusion=False)
    else:
        key=OPTIONS[mode]
        handle=_route_norm_m28[(128 if key[2] else 129,)](*params,*key,
                                                          num_warps=4,enable_fp_fusion=False)
    if meta is not None: meta.update(norm_router.fingerprint(handle))
    if stamp is not None: assert stamp.setdefault(mode,handle) is handle
    return y,u,c,s,logits


def one(d,mode,handles=None):
    return launch(d["norm_x"],d["residual"],d["gamma"],d["router_w"],mode,stamp=handles)


def bitdiff(v,w):
    dtype={1:torch.int8,2:torch.int16,4:torch.int32}[v.element_size()]
    return (v.view(dtype)!=w.view(dtype)).sum()


@torch.no_grad()
def study(cases,paths,plan,report,args):
    for name,h in plan["decode"].items(): assert sha(Path(name+".so"))==h
    f=prepare()
    post,lib=load_tail()
    assert lib==plan["decode"]["down_tail"]
    rows=decode_rows(cases,paths)
    r=dict(complete=False,commit=report["study"],bus=report["bus"],ref=report["ref"],
           capture=report["index"],control=plan["decode"],layers=[0,12,24,47],
           steps=127,checks={},binaries={},order=["Y","Updated","Code","Scale","Logit"])
    handles={}
    def save(): Path("ffn-router.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    truth=[]
    for d in rows.values():
        v=one(d,"s296",handles)
        for actual,expected in zip(v[2:],(d["x"][:1],d["xs"][:1],d["logits"])):
            assert torch.equal(actual,expected)
        truth.append(v)
    validators=[]
    for mode in ("s296",*OPTIONS):
        n=torch.zeros(5,dtype=torch.long,device="cuda")
        for i,d in enumerate(rows.values()):
            got=one(d,mode,handles)
            for k,(x,y) in enumerate(zip(got,truth[i],strict=True)):
                n[k]+=bitdiff(x,y)
        mismatch=n.tolist()
        if not any(mismatch): validators.append(mode)
        r["checks"][mode]=dict(count=len(rows),mismatch=mismatch)
        isa=inspect(handles[mode])
        r["binaries"][mode]=isa
        print("M28",mode,mismatch,isa["vgprs"],flush=True)
        save()
    sub=[rows[l,i] for i in (0,43,86,126) for l in r["layers"]]
    r.update(batch=len(sub),steps_timed=[0,43,86,126])
    def make(name,chain):
        def replay():
            out=[]
            for d in sub:
                v=one(d,name)
                if chain:
                    out.append(down(d,post,gate(d,0,f,v[2:])))
                else:
                    out.extend(v)
            return tuple(out)
        return replay
    for key in ("router","chain"):
        methods={k:make(k,key=="chain") for k in validators}
        result,actual=paired(methods,rounds=report["rounds"],burst=args.burst)
        if key=="chain":
            for seq in actual.values():
                assert all(torch.equal(v,d["output"]) for v,d in zip(seq,sub,strict=True))
        result["us_per_layer"]={k:t/len(sub) for k,t in result["median_us"].items()}
        print("M28",key,result["us_per_layer"],flush=True)
        r[key]=result
        save()
    r["complete"]=True
    save()
