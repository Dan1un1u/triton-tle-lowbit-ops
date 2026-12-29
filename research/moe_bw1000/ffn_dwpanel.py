"""M64. Down expert-weight K128 panel versus an address-only lane shuffle.
The storage experiments report offline packing separately and never invoice a
free pass over weights per token. They must enable *both* decode and prefill
with the same weight if promoted without a duplicate.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl
from bench_five import paired
from moe_next import binary_id
from ffn_isa import inspect
from ffn_round import _bf
from ffn_candidate import mapped,restore
import ffn_ops as ops


@triton.jit
def _down_lane(X,W,S,U,Out,v,j,M:tl.constexpr,PANEL:tl.constexpr,SWAP:tl.constexpr,
               NT:tl.constexpr,EARLY:tl.constexpr):
    token=tl.arange(0,M)
    begin=v&65535
    valid=token<(v>>23)
    owner=(v>>16)&127
    row=begin+token
    src=tl.where(valid,row,begin)
    col=j*128+tl.arange(0,128)
    if SWAP:
        wc=col//16*16+col%4*4+col//4%4
    else:
        wc=col
    k=tl.arange(0,128)
    x=X+src[:,None]*768+k[None,:]
    wc0=wc//PANEL*(PANEL*768)+wc%PANEL*128
    y=W+owner*2048*768+wc0[None,:]+k[:,None]
    z=tl.zeros((M,128),tl.int32)
    if EARLY: w=tl.load(U+owner*2048+col)
    for u in range(0,768,128):
        z=tl.dot(tl.load(x+u),tl.load(y+u*PANEL),z,out_dtype=tl.int32)
    if SWAP:
        a=tl.reshape(tl.trans(tl.reshape(z,(M,8,4,4)),(0,1,3,2)),(M,128))
    else:
        a=z
    s=tl.load(S+src)
    if not EARLY: w=tl.load(U+owner*2048+col)
    b=_bf(a.to(tl.float32)*s[:,None]*w[None,:],True)
    addr=Out+row[:,None]*2048+col[None,:]
    if NT:
        tl.store(addr,b,valid[:,None],cache_modifier=".cs")
    else:
        tl.store(addr,b,valid[:,None])


@triton.jit
def _dwpanel(X,W,S,U,Packet,Out,PANEL:tl.constexpr,SWAP:tl.constexpr,NT:tl.constexpr,
             EARLY:tl.constexpr):
    pid=tl.program_id(0)
    v=tl.load(Packet+pid//16)
    n=v>>23
    col=pid%16
    if n>64:
        _down_lane(X,W,S,U,Out,v,col,128,PANEL,SWAP,NT,EARLY)
    elif n>32:
        _down_lane(X,W,S,U,Out,v,col,64,PANEL,SWAP,NT,EARLY)
    elif n>0:
        _down_lane(X,W,S,U,Out,v,col,32,PANEL,SWAP,NT,EARLY)


CASES={
    "row":(1,False,False,False),
    "shuffle16":(1,True,False,False),
    "stream":(1,False,True,False),
    "p16":(16,False,False,False),
    "p128":(128,False,False,False),
    "p2048":(2048,False,False,False),
    "scale_first":(1,False,False,True),
}


def weight(w,p):
    if p==1: return w
    return w.view(128,2048//p,p,6,128).transpose(2,3).contiguous().view_as(w)


def run(x,s,w,u,packet,case,h=None):
    y=x.new_empty((65536,2048),dtype=torch.bfloat16)
    k=_dwpanel[(ops.TILES*16,)](x,w,s,u,packet,y,*CASES[case],
                    num_warps=8,num_stages=2,sched_latency="mmac5-ds10",enable_fp_fusion=False)
    if h is not None: h["down"]=k
    return y


def study(paths,r,args,load):
    r.update(diagnostic=True,meaning="Down ready with unchanged x, row scales, and final BF16 output.")
    r["storage"]=dict(bytes_per_layer=128*2048*768,extra_if_duplicated=128*2048*768*48)
    for path in paths:
        d=load(path)
        x,s,w,u=(d[i] for i in ("mid","scale","dw","dws"))
        assert w.is_contiguous() and w.dtype==torch.int8
        meta=mapped(ops.maps(d["counts"]),"joint49")
        choices={1:w}
        checks={}
        for p in (16,128,2048):
            a=choices[p]=weight(w,p)
            assert torch.equal(a.view(128,2048//p,6,p,128).transpose(2,3),w.view(128,2048//p,p,6,128))
        def down(label,h=None):
            if label=="joint49": return restore(x,s,w,u,meta,label,h)
            return run(x,s,choices[CASES[label][0]],u,meta[2],label,h)
        def merged(label):
            return ops.merge(down(label),d["weights"],d["inverse"],d["factor"])
        fs={}
        for label in ["joint49",*CASES]:
            ptr={}
            y=down(label,ptr)
            assert torch.equal(y.view(torch.int16),d["down"].view(torch.int16)),label
            k=ptr["down"]
            sig=binary_id(k)
            assert r["binaries"].setdefault(label,sig)==sig
            if sig["sha256"] not in r["isa"]: r["isa"][sig["sha256"]]=inspect(k)
            fs[label]=lambda g=label:down(g)
            del y
        row=dict(site=d["call"],checks=dict(exact=True,rows=65536))
        for name,fns,ref in (("down",fs,d["down"]),
                    ("down_merge",{k:lambda c=k:merged(c) for k in fs},d["out"])):
            t,raw=paired(fns,rounds=r["rounds"],burst=args.burst)
            assert all(torch.equal(y.view(torch.int16),ref.view(torch.int16)) for y in raw.values()),name
            row[name]=t
            print("M64",d["call"],name,t["median_us"],flush=True)
            del raw
        r["tests"].append(row)
        del d,choices,x,s,w,u,fs,a
    r["verified"]=True
    Path("ffn-dwpanel.json").write_text(json.dumps(r,allow_nan=False)+"\n")
