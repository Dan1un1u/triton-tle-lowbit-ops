"""M85. One reversible Down layout for grouped INT8 MMAC and Decode DOT4."""
import json
from pathlib import Path
import time
import torch
import triton
import triton.language as tl
from ffn_round import _bf
from bench_five import paired


LAYOUTS={18:(1,768),19:(16,128),20:(128,128),21:(2048,128),
         22:(128,256),23:(2048,256),24:(128,64),25:(2048,64),
         60:(16,64),61:(32,64),62:(128,64),63:(2048,64)}


def panel(w,mode):
    p,k=LAYOUTS[mode]
    assert w.is_contiguous() and w.shape==(128,2048,768) and w.dtype==torch.int8
    return w.view(128,2048//p,p,768//k,k).transpose(2,3).contiguous().view_as(w)


def recover(w,mode):
    p,k=LAYOUTS[mode]
    return w.view(128,2048//p,768//k,p,k).transpose(2,3).contiguous().view_as(w)


@triton.jit
def _read_panel(X,W,S,U,Y,t,j,M:tl.constexpr,P:tl.constexpr,K:tl.constexpr,A:tl.constexpr=1):
    off=t&65535
    e=(t>>16)&127
    i=tl.arange(0,M)
    r=off+i
    valid=i<(t>>23)
    row=tl.where(valid,r,off)
    b=tl.arange(0,128)
    col=j*128+b
    if A==0:
        ax=X+row[:,None]*832+b[None,:]
    else:
        ax=X+((row//A)*(768*A)+(row%A)*128)[:,None]+b[None,:]
    wc=(col//P)*(P*768)+(col%P)*K
    wi=(b//K)*(P*K)+b%K
    bw=W+e*2048*768+wc[None,:]+wi[:,None]
    z=tl.zeros((M,128),tl.int32)
    for u in range(0,768,128):
        if K<=128:
            wk=u*P
        else:
            wk=(u//K)*(P*K)+u%K
        z=tl.dot(tl.load(ax+u*(A if A>1 else 1)),tl.load(bw+wk),z,out_dtype=tl.int32)
    sx=tl.load(S+row)
    sw=tl.load(U+2048*e+col)
    v=_bf(z.to(tl.float32)*sx[:,None]*sw[None,:],True)
    tl.store(Y+r[:,None]*2048+col[None,:],v,valid[:,None])


@triton.jit
def _shared_dw(X,W,S,U,Packet,Y,P:tl.constexpr,K:tl.constexpr,A:tl.constexpr=1):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//16)
    n=t>>23
    if n>64:
        _read_panel(X,W,S,U,Y,t,pid%16,128,P,K,A)
    elif n>32:
        _read_panel(X,W,S,U,Y,t,pid%16,64,P,K,A)
    elif n>0:
        _read_panel(X,W,S,U,Y,t,pid%16,32,P,K,A)


def down(x,w,s,u,packet,mode,ptr=None,activation=1):
    y=x.new_empty((65536,2048),dtype=torch.bfloat16)
    p,k=LAYOUTS[mode]
    # A singleton N panel is contiguous for every Q. Q=128 avoids
    # dynamic quotient/remainder by 768 inside a six-iteration loop.
    obj=_shared_dw[(639*16,)](x,w,s,u,packet,y,p,128 if p==1 else k,activation,num_warps=8,num_stages=2,
                               sched_latency="mmac5-ds10",enable_fp_fusion=False)
    if ptr is not None: ptr["down"]=obj
    return y


def prefill(paths,r,args,load,oracle,check):
    from ffn_compare import probes
    # New physical views are built outside replay. Keep references to only
    # one site's weights at once. Compare all choices against the row layout.
    layouts={}
    def prepare(path):
        layouts.clear()
        d=load(path)
        for mode in range(18,26):
            torch.cuda.synchronize()
            start=time.perf_counter()
            v=layouts[mode]=panel(d["dw"],mode)
            torch.cuda.synchronize()
            r.setdefault("pack_s",{}).setdefault(str(mode),[]).append(time.perf_counter()-start)
            assert torch.equal(recover(v,mode),d["dw"])
        return d
    changes={str(m):lambda d,meta,c,s,ptr,mode=m:down(c,layouts[mode],s,d["dws"],meta[2],mode,ptr)
             for m in LAYOUTS if m<60}
    r["layouts"]=LAYOUTS
    probes(paths,r,args,prepare,oracle,check,changes,False,"shared-dw")


@torch.no_grad()
def decode(cases,paths,plan,r,args):
    from ffn_dec_pair import build
    from ffn_decode import decode_rows,gate
    from ffn_router import bitdiff,launch
    from ffn_epilogue import dispatch,pytorch
    from ffn_native import sha
    from moe_replay import l2
    for name,h in plan["decode"].items(): assert sha(Path(name+".so"))==h
    (_,old,fused,tail),libs=build()
    rows=decode_rows(cases,paths)
    assert len(rows)==508
    r.update(diagnostic=True,layouts=LAYOUTS,libraries=libs,sites=len(rows),checks={},errors={},times={})
    ref={}
    parts={}
    errs=[]
    for i,d in rows.items():
        y,q,s=ref[i]=dispatch(old,tail,d,31,True)
        assert not bitdiff(y,d["output"]).item()
        if getattr(args,"defer_routes",False):
            z,m,parts[i]=pytorch(d,components=True)
        else:
            z,m=pytorch(d)
        errs.append((i,l2(y,z),l2(q.float()*s[:,None],m)))
    r["reference"]={k:max(errs,key=lambda q:q[j]) for j,k in ((1,"out"),(2,"encoded"))}
    assert max(max(x[1:]) for x in errs)<.01
    if getattr(args,"defer_routes",False):
        from ffn_defer_routes import probe
        return probe(cases,rows,old,fused,tail,ref,parts,r,args,plan["prior_compact"])
    if getattr(args,"decode_capacity",False):
        from ffn_capacity import probe
        return probe(rows,old,fused,tail,r,args)
    if getattr(args,"forward_product",False) or (getattr(args,"schedule_tail",False) and "prior_compact" in plan):
        from ffn_handoff import probe
        return probe(rows,old,fused,tail,ref,r,args,plan.get("prior_compact"))
    toks=[(l,step) for step in (0,43,86,126) for l in (0,12,24,47)]
    sector=getattr(args,"sectors",False)
    modes=[31,18,19,20,21,*range(40,52)] if sector else [31,*range(18,26)]
    cohort=getattr(args,"cohort",False)
    if cohort: modes=[31,18,*range(52,58)]
    compact=getattr(args,"compact_tail",False)
    if compact: modes=[31,18,*range(60,80)]
    quad=getattr(args,"quad_tail",None)
    if quad: modes=[31,18,*range(quad,96,4)]
    scatter=getattr(args,"scatter_tail",False)
    if scatter: modes=[31,18,64,96,100,104]
    phase=getattr(args,"phase_tail",False)
    if phase: modes=[31,18,64,108,112,116]
    balance=getattr(args,"balance_tail",False)
    if balance: modes=[31,18,64,120,124,128,132,136]
    read_floor=getattr(args,"read_floor",False)
    if read_floor: modes=[31,18,64]
    schedule=getattr(args,"schedule_tail",False)
    if schedule: modes=[31,18,64,140,144,148,152,156]
    r["sector_map"]={m:(18 if m>=52 else 19+(m-40)%3 if m>=40 else m) for m in modes}
    if compact: r["sector_map"]={m:(60+(m-60)%4 if m>=60 else m) for m in modes}
    weights={}
    table={}
    for mode in modes:
        layout=r["sector_map"][mode]
        stage={}
        for l in (0,12,24,47):
            raw=rows[l,0]["dw"]
            if (l,layout) not in weights:
                w=raw if layout in (31,18) else panel(raw,layout)
                if layout!=31: assert torch.equal(recover(w,layout),raw)
                weights[l,layout]=w
            stage[l]=weights[l,layout]
        alt={i:dict(d,dw=stage[i[0]]) for i,d in rows.items()}
        err=torch.zeros(4,dtype=torch.long,device="cuda")
        for i,d in alt.items():
            z=dispatch(old,tail,d,mode,True)
            for j,(got,want) in enumerate(zip(z,ref[i],strict=True)):
                err[j]+=bitdiff(got,want)
            err[3]+=bitdiff(dispatch(old,tail,d,mode),ref[i][0])
        val=r["checks"][mode]=err.tolist()
        assert not any(val),(mode,val)
        table[mode]=[alt[i] for i in toks]
        del stage,alt
    def invoke(d,mode,full):
        if not full: return dispatch(old,tail,d,mode)
        a=launch(d["norm_x"],d["residual"],d["gamma"],d["router_w"],"early_finite")
        g=gate(d,10,fused,a[2:])
        return dispatch(old,tail,d,mode,triple=g)
    if compact:
        # The real uninstrumented four-site x 127-step graph consumer,
        # including early_finite and selected_mv. The timing ring below
        # is shorter. Never infer full correctness from that sample alone.
        r["chain_mismatch"]={}
        for mode in modes:
            if mode<60: continue
            layout=r["sector_map"][mode]
            err=torch.zeros((),device="cuda",dtype=torch.long)
            for i,d in rows.items():
                y=invoke(dict(d,dw=weights[i[0],layout]),mode,True)
                err+=bitdiff(y,ref[i][0])
            r["chain_mismatch"][mode]=int(err.item())
            assert not r["chain_mismatch"][mode],mode
    for name,full in (("tail",False),("chain",True)):
        fs={str(m):lambda k=m:tuple(invoke(d,k,full) for d in table[k]) for m in modes}
        t,result=paired(fs,rounds=r["rounds"],burst=args.burst)
        for got in result.values():
            assert all(not bitdiff(x,ref[i][0]).item() for x,i in zip(got,toks,strict=True))
        t["us_per_layer"]={k:v/len(toks) for k,v in t["median_us"].items()}
        r["times"][name]=t
        print("M85",name,t["us_per_layer"],flush=True)
    if read_floor:
        from ffn_read_floor import probe
        probe(table[64],lambda d:gate(d,10,fused)[0],lambda d:invoke(d,64,False),r,args)
    r["verified"]=True
    path="ffn-cohort.json" if cohort else "ffn-sectors.json" if sector else "ffn-shared-decode.json"
    Path("ffn-schedule.json" if schedule else "ffn-read-floor.json" if read_floor else "ffn-balance.json" if balance else "ffn-phase.json" if phase else
         "ffn-scatter.json" if scatter else "ffn-quad.json" if quad else
         "ffn-compact.json" if compact else path).write_text(
        json.dumps(r,allow_nan=False)+"\n")
