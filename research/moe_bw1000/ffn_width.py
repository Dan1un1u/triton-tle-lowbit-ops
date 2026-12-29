"""M51. Reuse one operand on full expert pairs without changing tail work.
Only fuse already-full rows. No fresh routing, padding, extra panel or host read.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl

from bench_five import paired
from moe_next import binary_id
from ffn_isa import inspect
from ffn_round import _bf,_inv
from ffn_partial import _block
from ffn_candidate import mapped,project,restore
import ffn_ops as ops


@triton.jit
def _body(X,W,S,U,O,Y,t,j,G:tl.constexpr,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
          R:tl.constexpr=1,INV:tl.constexpr=8):
    n=(t>>23) if M!=256 else 256
    e=(t>>16)&127
    r=tl.arange(0,M)
    row=(t&65535)+r
    b=tl.arange(0,N)
    k=tl.arange(0,K)
    if G:
        ix=tl.load(O+row,r<n,0).to(tl.int32)//8
        if N==256:
            col=j*256+b
        else:
            col=(j//2)*256+(j%2)*64+b//64*128+b%64
        if R==1:
            x=X+ix[:,None]*2048+k[None,:]
        elif R==0:
            x=X+ix[:,None]*2112+k[None,:]
        else:
            base=(ix//R)*(2048*R)+(ix%R)*64
            x=X+base[:,None]+k[None,:]
        w=W+e*1536*2048+((col//16)*32768+(col%16)*64)[None,:]+k[:,None]
        a=tl.zeros((M,N),tl.int32)
        for p in range(0,2048,64):
            a=tl.dot(tl.load(x+p*(R if R>1 else 1)),tl.load(w+p*16),a,out_dtype=tl.int32)
        sx=tl.load(S+ix)
        sw=tl.load(U+e*1536+col)
        v=_bf(a.to(tl.float32)*sx[:,None]*sw[None,:],True).to(tl.float32)
        gate,up=tl.split(tl.trans(tl.reshape(v,(M,2,N//2)),(0,2,1)))
        y=_bf(gate*up*_inv(gate,S,INV),True)
        tl.store(Y+row[:,None]*768+j*(N//2)+tl.arange(0,N//2)[None,:],y,r[:,None]<n)
    else:
        ix=tl.where(r<n,row,t&65535)
        col=j*N+b
        x=X+ix[:,None]*768+k[None,:]
        w=W+e*2048*768+col[None,:]*768+k[:,None]
        a=tl.zeros((M,N),tl.int32)
        for p in range(0,768,K):
            a=tl.dot(tl.load(x+p),tl.load(w+p),a,out_dtype=tl.int32)
        sx=tl.load(S+ix)
        sw=tl.load(U+e*2048+col)
        y=_bf(a.to(tl.float32)*sx[:,None]*sw[None,:],True)
        tl.store(Y+row[:,None]*2048+col[None,:],y,r[:,None]<n)


@triton.jit
def _wide(X,W,S,U,O,Packet,Y,G:tl.constexpr,PAIR:tl.constexpr,K:tl.constexpr,
          THIRD:tl.constexpr=False,R:tl.constexpr=1,INV:tl.constexpr=8):
    count:tl.constexpr=12 if G else 16
    parts:tl.constexpr=count if PAIR else count//2
    tile=tl.program_id(0)//parts
    part=tl.program_id(0)%parts
    t=tl.load(Packet+tile)
    n=t>>23
    tiny:tl.constexpr=64 if G else 32
    if n>0:
        if PAIR:
            pair=tl.load(Packet+(tile^1),(tile^1)<639,0)
            if (n==128)&((pair>>16)==(t>>16)):
                if (tile&1)==0:
                    _body(X,W,S,U,O,Y,t,part,G,256,128,K)
            elif n>tiny:
                _block(X,W,S,U,O,Y,t,part,G,128,8 if G else 9,0)
            else:
                _block(X,W,S,U,O,Y,t,part,G,tiny,8 if G else 9,0)
        else:
            if n>tiny:
                _body(X,W,S,U,O,Y,t,part,G,128,256,K,R,INV)
            elif THIRD and n<=32:
                _body(X,W,S,U,O,Y,t,part,G,32,256,K,R,INV)
            else:
                _body(X,W,S,U,O,Y,t,part,G,tiny,256,K,R,INV)


def full_gate(d,meta,key,ptr=None):
    from ffn_recipe import WIDE
    waves,priority,third=WIDE[key]
    y=torch.empty((65536,768),device=d["x"].device,dtype=torch.bfloat16)
    opts=dict(sched_latency="mmac5-ds10") if priority else {}
    k=_wide[(ops.TILES*6,)](d["x"],d["w"],d["xs"],d["ws"],d["order"],meta[2],
                           y,True,False,64,third,num_warps=waves,num_stages=2,
                           enable_fp_fusion=False,**opts)
    if ptr is not None: ptr["gate"]=k
    return y


def run(d,meta,gate,mode,ptr=None):
    if mode=="seed45p":
        if gate: return project(d,meta,mode,ptr)
        return restore(d["mid"],d["scale"],d["dw"],d["dws"],meta,mode,ptr)
    x,w,sx,sw,order=(d["x"],d["w"],d["xs"],d["ws"],d["order"]) if gate else (
         d["mid"],d["dw"],d["scale"],d["dws"],d["mid"])
    y=torch.empty((65536,768 if gate else 2048),device=x.device,dtype=torch.bfloat16)
    row=mode.startswith("pair")
    opt={"kpack":2} if gate and mode.endswith("p") else (
            {"sched_latency":"mmac5-ds10"} if not gate else {})
    size=ops.TILES*(12 if gate else 16)//(1 if row else 2)
    k=_wide[(size,)](x,w,sx,sw,order,meta[2],y,gate,row,128 if mode.endswith("k") else 64,
                       num_warps=8,num_stages=2,enable_fp_fusion=False,**opt)
    if ptr is not None: ptr["gate" if gate else "down"]=k
    return y


def study(paths,r,args,load):
    r.update(diagnostic=True,meaning="Identical task slots except coalesced full pairs or adjacent columns.")
    for path in paths:
        d=load(path)
        ref=ops.maps(d["counts"])
        meta=mapped(ref,"seed45p")
        t=meta[2]
        first,second=t[:-1:2],t[1::2]
        valid=((first>>16)==(second>>16))&((first>>23)==128)
        assert ((second[valid]-first[valid])==128).all()
        row=dict(site=d["call"],fully_merged_rows=int(valid.sum())*256,checks={})
        for key in ("gate","down"):
            g=key=="gate"
            compare=ops.gate(d,ref) if g else d["down"]
            fs={}
            for label in ["seed45p","pair","wide"]+(["pairp","widep"] if g else ["pairk","widek"]):
                ptr={}
                v=run(d,meta,g,label,ptr)
                assert torch.equal(v.view(torch.int16),compare.view(torch.int16)),(key,label)
                k=ptr[key]
                code=binary_id(k)
                assert r["binaries"].setdefault(key+"_"+label,code)==code
                if code["sha256"] not in r["isa"]: r["isa"][code["sha256"]]=inspect(k)
                fs[label]=lambda m=label:run(d,meta,g,m)
                del v
            result,a=paired(fs,rounds=r["rounds"],burst=args.burst)
            assert all(torch.equal(v.view(torch.int16),compare.view(torch.int16)) for v in a.values())
            print("M51",d["call"],key,row["fully_merged_rows"],result["median_us"],flush=True)
            row[key]=result
            row["checks"][key]=dict(exact=True,values=compare.numel())
            del a,compare
        r["tests"].append(row)
        del d
    r["verified"]=True
    Path("ffn-width.json").write_text(json.dumps(r,allow_nan=False)+"\n")


def inverse_probe(paths,report,args,load,oracle,check):
    from ffn_compare import probes
    def one(d,meta,ptr,inv):
        y=d["x"].new_empty((65536,768),dtype=torch.bfloat16)
        code=_wide[(ops.TILES*6,)](d["x"],d["w"],d["xs"],d["ws"],d["order"],
                                  meta[2],y,True,False,64,True,1,inv,num_warps=8,
                                  num_stages=2,enable_fp_fusion=False)
        if ptr is not None: ptr["gate"]=code
        return y
    assert "tier61" in report["arms"]
    good=[i for i in (9,12,13,14,15,16) if report["inverse"][i]["tested"]==65280
                                      and report["inverse"][i]["mismatch"]==0]
    report["eligible"]=good
    probes(paths,report,args,load,oracle,check,
           {f"inv{i}":lambda d,m,c,s,h,j=i:one(d,m,h,j) for i in good},True,"sigmoid")
