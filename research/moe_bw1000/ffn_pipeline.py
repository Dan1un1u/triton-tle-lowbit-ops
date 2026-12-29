"""M39. Keep 128x128, exact row ownership and FP32 scale order.
Perturb the dependency between register loads, LDS writes and next dot.
"""
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from bench_five import paired
import ffn_ops as ops
from ffn_round import _bf,_inv
from ffn_isa import inspect
from moe_next import binary_id


@triton.jit
def _advance(k,step:tl.constexpr,B:tl.constexpr):
    if B==32 and step==16:
        return (k//64)*1024+(k%64)
    return k*step


@triton.jit
def _steps(X,W,SX,SW,Head,Order,Y,GATE:tl.constexpr,B:tl.constexpr,LOOP:tl.constexpr,
           EARLY:tl.constexpr,INV:tl.constexpr=9,ALIGNED:tl.constexpr=0):
    N:tl.constexpr=1536 if GATE else 2048
    K:tl.constexpr=2048 if GATE else 768
    step:tl.constexpr=16 if GATE else 1
    tile=tl.program_id(0)//(N//128)
    slot=tl.program_id(0)%(N//128)
    code=tl.load(Head+tile)
    if code>0:
        start=code&65535
        expert=(code>>16)&127
        used=code>>23
        i=tl.arange(0,128)
        if GATE:
            src=tl.load(Order+start+i,i<used,0).to(tl.int32)//8
            col=slot//2*256+slot%2*64+i//64*128+i%64
            pos=(col//16)*(16*K)+(col%16)*64
        else:
            src=start+tl.where(i<used,i,0)
            col=slot*128+i
            pos=col*K
        p=X+src[:,None]*K+tl.arange(0,B)[None,:]
        q=W+expert*N*K+tl.arange(0,B)[:,None]+pos[None,:]
        if EARLY:
            xs=tl.load(SX+src)
            ws=tl.load(SW+expert*N+col)
        a=tl.zeros((128,128),tl.int32)
        if LOOP==-1:
            for k in tl.static_range(0,K,B):
                a=tl.dot(tl.load(p+k),tl.load(q+_advance(k,step,B)),a,out_dtype=tl.int32)
        elif LOOP==-2:
            x=tl.load(p)
            w=tl.load(q)
            for k in range(B,K,B):
                nx=tl.load(p+k)
                nw=tl.load(q+_advance(k,step,B))
                a=tl.dot(x,w,a,out_dtype=tl.int32)
                x=nx
                w=nw
            a=tl.dot(x,w,a,out_dtype=tl.int32)
        elif LOOP==-3:
            # Keep one half-step in registers beyond the next dot. The two
            # K slices of each iteration are in the same order as S296.
            x=tl.load(p)
            w=tl.load(q)
            for k in range(2*B,K,2*B):
                hx=tl.load(p+k-B)
                if ALIGNED==2:
                    tl.static_assert(GATE and B==32)
                    hw=tl.load(q+k*16-992)
                elif ALIGNED==1:
                    hw=tl.load(q+tl.multiple_of(_advance(k-B,step,B),32))
                else:
                    hw=tl.load(q+_advance(k-B,step,B))
                a=tl.dot(x,w,a,out_dtype=tl.int32)
                x=tl.load(p+k)
                if ALIGNED==2:
                    w=tl.load(q+k*16)
                elif ALIGNED==1:
                    w=tl.load(q+tl.multiple_of(_advance(k,step,B),32))
                else:
                    w=tl.load(q+_advance(k,step,B))
                a=tl.dot(hx,hw,a,out_dtype=tl.int32)
            a=tl.dot(x,w,a,out_dtype=tl.int32)
            a=tl.dot(tl.load(p+(K-B)),tl.load(q+_advance(K-B,step,B)),a,out_dtype=tl.int32)
        else:
            for k in tl.range(0,K,B,loop_unroll_factor=LOOP):
                if ALIGNED:
                    offset=tl.multiple_of(_advance(k,step,B),32)
                    a=tl.dot(tl.load(p+k),tl.load(q+offset),a,out_dtype=tl.int32)
                else:
                    a=tl.dot(tl.load(p+k),tl.load(q+_advance(k,step,B)),a,out_dtype=tl.int32)
        if not EARLY:
            xs=tl.load(SX+src)
            ws=tl.load(SW+expert*N+col)
        f=_bf(a.to(tl.float32)*xs[:,None]*ws[None,:],True)
        r=start+i
        if GATE:
            g,h=tl.split(tl.trans(tl.reshape(f.to(tl.float32),(128,2,64)),(0,2,1)))
            y=_bf(g*h*_inv(g,SX,INV),True)
            tl.store(Y+r[:,None]*768+slot*64+tl.arange(0,64)[None,:],y,i[:,None]<used)
        else:
            tl.store(Y+r[:,None]*N+col[None,:],f,i[:,None]<used)


# Factor and stage comparisons use the same shape. For a shorter K slab
# the same maximum per-block LDS budget can hold one further stage.
def cases(gate):
    k,w=(64,4) if gate else (128,8)
    d={"clone":(k,w,1,2,False),
       "early":(k,w,1,2,True),
       "unroll2":(k,w,2,2,False),
       "pre":(k,w,-2,1,False),
       "pre2":(k,w,-3,1,False),
       "pre3":(k,w,-2,2,False)}
    if not gate:
        d["static"]=k,w,-1,1,False
        d["pre4"]=k,4,-2,1,False
        d["compact"]=64,4,1,3,False
        d["pair"]=64,4,-3,1,False
    else:
        d["compact"]=32,w,1,3,False
        d["pair"]=32,w,-3,1,False
        d["aligned"]=d["compact"]
        d["pair_hint"]=d["pair"]
        d["pair_affine"]=d["pair"]
    return d


def run(c,w,s,ws,pkt,order,gate,option,handles=None):
    kind="gate" if gate else "down"
    kw={} if gate else {"sched_latency":"mmac5-ds6"}
    bk,warps,unroll,stages,early=cases(gate)[option]
    out=torch.empty((65536,768 if gate else 2048),device=c.device,dtype=torch.bfloat16)
    align={"aligned":1,"pair_hint":1,"pair_affine":2}.get(option,0)
    k=_steps[(ops.TILES*(12 if gate else 16),)](c,w,s,ws,pkt,order,out,gate,bk,unroll,early,9,align,
                    num_warps=warps,num_stages=stages,enable_fp_fusion=False,**kw)
    if handles is not None: handles[kind]=k
    return out


def study(paths,r,args,load):
    from ffn_candidate import mapped,project,restore
    assert "px27" in r["arms"]
    def save(): Path("ffn-pipeline.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    for path in paths:
        d=load(path)
        reg=ops.maps(d["counts"])
        packet=mapped(reg,"px27")
        res={"site":d["call"],"checks":{}}
        for op in ("gate","down"):
            gate=op=="gate"
            expected=ops.gate(d,reg) if gate else d["down"]
            def call(k,h=None):
                if k=="px27":
                    if gate: return project(d,packet,k,h)
                    return restore(d["mid"],d["scale"],d["dw"],d["dws"],packet,k,h)
                x=(d["x"],d["w"],d["xs"],d["ws"]) if gate else (d["mid"],d["dw"],d["scale"],d["dws"])
                return run(*x,packet[-1],d["order"],gate,k,h)
            methods={}
            seen={}
            for k in ("px27",*cases(gate)):
                if args.pipeline!=["all"] and k not in ("px27","clone",*args.pipeline): continue
                ident=op+"_"+k
                h={}
                got=call(k,h)
                b=binary_id(h[op])
                assert r["binaries"].setdefault(ident,b)==b
                sha=b["sha256"]
                if sha not in r["isa"]:
                    a=r["isa"][sha]=inspect(h[op])
                    assert a["static"]["v_mmac_i32_16x16x32_i8"]>0
                    print("M39",ident,a["vgprs"],a["lds"],a["spills"],flush=True)
                assert torch.equal(got.view(torch.int16),expected.view(torch.int16)),ident
                res["checks"][ident]=True
                del got
                if sha not in seen:
                    methods[k]=lambda choice=k:call(choice)
                    seen[sha]=k
            rec,outputs=paired(methods,rounds=r["rounds"],burst=args.burst)
            assert all(torch.equal(x.view(torch.int16),expected.view(torch.int16)) for x in outputs.values())
            del expected,outputs
            res[op]=rec
            print(op,"M39",res["site"],rec["median_us"],flush=True)
        r["tests"].append(res)
        save()
    r["verified"]=True
    save()
