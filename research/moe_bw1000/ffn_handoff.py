"""M172. Map Gate and Up to the same wave and pass only rounded products.

The chain measurement includes the real expert selection, both projections
and both scale conversions. The product-only ABI is internal to this probe.
"""
import ctypes as ct
import json
from pathlib import Path

import torch

from bench_five import paired
from ffn_decode import gate
from ffn_epilogue import dispatch
from ffn_native import library,sha
from ffn_router import bitdiff,launch
from ffn_shared_dw import panel,recover


def grid(fn,g):
    x,u=[v.contiguous() for v in g.chunk(2,dim=1)]
    assert g.shape==(8,1536) and x.dtype==torch.bfloat16
    out=torch.empty_like(x)
    rc=fn(x.data_ptr(),u.data_ptr(),out.data_ptr(),x.numel(),7,torch.cuda.current_stream().cuda_stream)
    if rc: raise RuntimeError(f"rounded product grid failed {rc}")
    return out


@torch.no_grad()
def probe(rows,old,normal,tail,ref,r,args,prior=None):
    if not args.schedule_tail:
        lib,h=library("ffn_product")
        writer=lib.ffn_product
        writer.argtypes,writer.restype=normal.argtypes,normal.restype
        r["libraries"]["ffn_product"]=h
    def from_receipt(key,signature):
        path=Path("prior_"+key+".so")
        assert sha(path)==prior["libraries"][key]
        fn=getattr(ct.CDLL(str(path.resolve())),key)
        fn.restype,fn.argtypes=signature.restype,signature.argtypes
        return fn
    if prior:
        assert prior["bus"]==r["bus"] and prior["gate"]==10 and prior["tail"]==64
        registered_gate=from_receipt("ffn_rank",normal)
        registered_tail=from_receipt("ffn_tail",tail)
        r["prior_compact"]=prior
    oracle=library("ffn_tail")[0].tail_grid
    oracle.argtypes=[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]
    oracle.restype=ct.c_int
    p16={}
    for layer in (0,12,24,47):
        w=rows[layer,0]["dw"]
        p16[layer]=panel(w,60)
        assert torch.equal(recover(p16[layer],60),w)
    data={i:dict(d,dw=p16[i[0]]) for i,d in rows.items()}
    def projected(d,mode,n=None):
        if mode==-1: return gate(d,10,registered_gate,n)
        return gate(d,mode,normal if mode==10 else writer,n)
    if args.step_tail:
        from ffn_step_xfer import init
        alternate=init(r,tail)
        scale=torch.stack([entry[2].reshape(-1) for entry in ref.values()])
        assert scale.shape==(508,8) and torch.isfinite(scale).all()
        valid=(scale==0)|(scale>=2.**-102)
        assert valid.all(), "unguarded experiment would leave its declared domain"
        r.update(diagnostic=True,scale_proof=dict(rows=scale.numel(),zero=int((scale==0).sum()),
                 unsupported=int((~valid).sum()),bounds_only=[188,192]))
    if args.distribute_tail:
        lib,digest=library("ffn_distribution")
        alternate=lib.ffn_distribution
        alternate.argtypes,alternate.restype=tail.argtypes,tail.restype
        r["libraries"]["ffn_distribution"]=digest
        r.update(diagnostic=True,wave_test=True)
    def post(p,t):
        if args.distribute_tail and t>=200:
            assert p==13 and t in range(200,221,4)
            return alternate
        if args.step_tail and t>=172:
            assert p==13 and t in (172,176,180,184,188,192)
            return alternate
        return registered_tail if p==-1 else tail
    def front(d):
        return launch(d["norm_x"],d["residual"],d["gamma"],d["router_w"],"early_finite")[2:]
    def step(d,p,t):
        return dispatch(old,post(p,t),d,t,triple=projected(d,p,front(d)))
    modes={"control":(10,64),"remap":(12,64),"forward":(13,160),
           "read_p":(10,140),"forward_p":(13,164),
           "read_w":(10,148),"forward_w":(13,168)}
    if args.schedule_tail:
        modes={str(t):(10,t) for t in (64,140,144,148,152,156)}
    if args.step_tail:
        assert prior is None
        modes={k:v for k,v in modes.items() if k in ("control","forward","forward_p","forward_w")}
        modes.update(bits=(13,172),residual=(13,176),bits_wait=(13,180),residual_wait=(13,184),
                     bits_bound=(13,188),residual_bound=(13,192))
    if args.distribute_tail:
        assert prior is None
        modes=dict(control=(10,64),forward=(13,160),forward_p=(13,164),
                   narrow=(13,200),sibling=(13,204),split=(13,208),
                   stride=(13,212),distant=(13,216),routefirst=(13,220))
    if prior: modes={"prior":(-1,64),**modes}
    from ffn_product_link import FIELDS as order
    r["product_layout"]=dict(pitch=1536,width=768,down_panel=60,dtype="BF16")
    r.update(producer_modes=modes,comparison=order)
    failures={key:torch.zeros(len(order),dtype=torch.long,device="cuda") for key in modes}
    selected=[(l,s) for s in (0,43,86,126) for l in (0,12,24,47)]
    values={key:{} for key in (-1,10,12,13)}
    for i,d in data.items():
        product=None if args.schedule_tail else grid(oracle,d["gates"])
        for key,(p,t) in modes.items():
            triple=projected(d,p,front(d))
            x,ids,prob=triple
            result=dispatch(old,post(p,t),d,t,True,triple=triple)
            got=(x[:,:768] if p==13 else x,ids,prob,*result,step(d,p,t),
                 dispatch(old,post(p,t),d,t,triple=triple))
            want=(product if p==13 else d["gates"],d["ids"],d["prob"],*ref[i],d["output"],ref[i][0])
            for j,(a,b) in enumerate(zip(got,want,strict=True)):
                assert a.shape==b.shape and a.dtype==b.dtype,(j,a.shape,b.shape)
                failures[key][j]+=bitdiff(a,b)
            if i in selected:values[p][i]=triple
    for key,err in failures.items():
        r["checks"][key]=err.tolist()
        assert not any(r["checks"][key]),(key,r["checks"][key])
    def run(name,variants,fn):
        timing,out=paired({k:lambda i=i:tuple(fn(x,*i) for x in selected)
                           for k,i in variants.items()},rounds=r["rounds"],burst=args.burst)
        for key,batch in out.items():
            p,t=variants[key]
            for i,v in zip(selected,batch,strict=True):
                wanted=values[p][i][0] if name=="gate" else ref[i][0]
                if name=="gate" and p==13: wanted=wanted[:,:768]
                assert v.shape==wanted.shape and not bitdiff(v,wanted).item(),(key,i)
        timing["us_per_layer"]={k:v/len(selected) for k,v in timing["median_us"].items()}
        r["times"][name]=timing
        print("M172",name,timing["us_per_layer"],flush=True)
    def read(i,p,t): return dispatch(old,post(p,t),data[i],t,triple=values[p][i])
    def write(i,p,t):
        x=projected(data[i],p)[0]
        return x[:,:768] if p==13 else x
    if not args.schedule_tail:
        run("gate",{k:v for k,v in modes.items() if k in ("prior","control","remap","forward")},write)
    run("tail",{k:v for k,v in modes.items() if k!="remap"},read)
    run("chain",modes,lambda i,p,t:step(data[i],p,t))
    if args.device_choice:
        import ffn_mode
        ffn_mode.lab(r,args,data,selected,ref,normal,tail,old,lambda g:grid(oracle,g),front,step)
    r.update(verified=True,route_width=8,consumers=128)
    name="ffn-schedule.json" if args.schedule_tail else "ffn-handoff.json"
    if args.distribute_tail:
        name="ffn-distribution.json"
        del r["consumers"]
        r["distribution"]={k:dict(groups=256 if t in (200,212) else 128,
            waves=8 if t<200 or t in (200,212) else 16) for k,(p,t) in modes.items()}
    with Path("ffn-step-tail.json" if args.step_tail else name).open("x") as f:
        json.dump(r,f,allow_nan=False)
