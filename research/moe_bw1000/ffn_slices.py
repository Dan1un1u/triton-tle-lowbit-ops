"""M43. Change physical INT8 product order at its sole producer.
The maximum and scale still cover all 768 columns. No copy in the timed path.
"""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl

from portable.swiglu import _swiglu_round_codes
from bench_five import paired
from ffn_isa import inspect
from ffn_round import _bf
import ffn_ops as ops
from ffn_candidate import mapped,restore
from moe_next import binary_id


@triton.jit
def _layout_encode(H,Y,S,HEIGHT:tl.constexpr,PAD:tl.constexpr):
    row=tl.program_id(0)*16+tl.arange(0,16)
    col=tl.arange(0,1024)
    mask=col[None,:]<768
    src=row[:,None]*768+col[None,:]
    f=tl.load(H+src,mask,0.).to(tl.float32)
    step=tl.max(tl.abs(f),1)*(1./127.)
    safe=tl.where(step>0.,step,1.)
    inv=1./safe
    q=f*inv[:,None]
    v=tl.fma(tl.fma(-q,safe[:,None],f),inv[:,None],q)
    if HEIGHT==0:
        dst=src
    else:
        dst=(row//HEIGHT*(768*HEIGHT)+(row%HEIGHT)*128)[:,None]+(
            col//128*(HEIGHT*128)+col%128)[None,:]
    tl.store(Y+dst,_swiglu_round_codes(v),mask)
    tl.store(S+row,step)
    if PAD:
        # A real guard, so that no read from the final partial CTA ever
        # observes uninitialized data or requires a per-row redirection.
        if tl.program_id(0)<8:
            tl.store(Y+65536*768+src,tl.full((16,1024),0,tl.int8),mask)
            tl.store(S+65536+row,tl.full((16,),0.,tl.float32))


@triton.jit
def _project_span(X,W,SX,SW,Y,word,group,M:tl.constexpr,HEIGHT:tl.constexpr,PAD:tl.constexpr):
    e=(word>>16)&127
    start=word&65535
    n=word>>23
    i=tl.arange(0,M)
    c=tl.arange(0,128)
    row=start+i
    if PAD:
        src=row
    else:
        src=start+tl.where(i<n,i,0)
    col=group*128+c
    if HEIGHT==0:
        x=X+src[:,None]*768+c[None,:]
        SK:tl.constexpr=128
    else:
        off=src//HEIGHT*(768*HEIGHT)+(src%HEIGHT)*128
        x=X+off[:,None]+c[None,:]
        SK:tl.constexpr=HEIGHT*128
    w=W+e*2048*768+col[None,:]*768+c[:,None]
    a=tl.zeros((M,128),tl.int32)
    for j in range(6):
        a=tl.dot(tl.load(x+j*SK),tl.load(w+j*128),a,out_dtype=tl.int32)
    sx=tl.load(SX+src)
    sw=tl.load(SW+e*2048+col)
    y=_bf(a.to(tl.float32)*sx[:,None]*sw[None,:],True)
    tl.store(Y+row[:,None]*2048+col[None,:],y,i[:,None]<n)


@triton.jit
def _consume_span(X,W,SX,SW,Packet,Y,HEIGHT:tl.constexpr,PAD:tl.constexpr):
    t=tl.program_id(0)
    word=tl.load(Packet+t//16)
    n=word>>23
    if n>32:
        _project_span(X,W,SX,SW,Y,word,t%16,128,HEIGHT,PAD)
    elif n>0:
        _project_span(X,W,SX,SW,Y,word,t%16,32,HEIGHT,PAD)


# The appended guard must hold at least HEIGHT rows and align to a panel.
CASES={"d41":(0,False),"row":(0,False),"pad":(0,True),
       "p128":(128,False),"p128safe":(128,True),"p512":(512,False),"k128":(65536,False)}


def encode(h,key,stamp=None):
    if key=="d41": return ops.encode(h,stamp)
    ht,pad=CASES[key]
    assert not pad or ht in (0,128)
    size=65536+128*int(pad)
    y=torch.empty((size,768),device=h.device,dtype=torch.int8)
    s=torch.empty(size,device=h.device,dtype=torch.float32)
    a=_layout_encode[(4096,)](h,y,s,ht,pad,num_warps=4,num_stages=1,enable_fp_fusion=False)
    if stamp is not None: stamp["encode"]=a
    return y,s


def consume(c,s,w,ws,meta,key,stamp=None):
    if key=="d41": return restore(c,s,w,ws,meta,key,stamp)
    ht,pad=CASES[key]
    assert c.shape[0]==len(s)==65536+128*int(pad)
    y=torch.empty((65536,2048),device=c.device,dtype=torch.bfloat16)
    a=_consume_span[(ops.TILES*16,)](c,w,s,ws,meta[2],y,ht,pad,num_warps=8,
                 num_stages=2,enable_fp_fusion=False,sched_latency="mmac5-ds10")
    if stamp is not None: stamp["down"]=a
    return y


def study(paths,r,args,load):
    assert "d41" in r["arms"]
    for path in paths:
        d=load(path)
        reg=ops.maps(d["counts"])
        meta=mapped(reg,"d41")
        h=ops.gate(d,reg)
        row=dict(site=d["call"],checks={})
        prepared={}
        def run(key,x,s,handle=None):
            return consume(x,s,d["dw"],d["dws"],meta,key,handle)
        for k,(width,pad) in CASES.items():
            stamp={}
            c,s=prepared[k]=encode(h,k,stamp)
            seen=c[:65536]
            if width:
                seen=seen.reshape(-1,6,width,128).transpose(1,2).reshape(65536,768)
            assert torch.equal(seen,d["mid"]) and torch.equal(s[:65536],d["scale"]),k
            if pad:
                assert c[65536:].count_nonzero().item()==s[65536:].count_nonzero().item()==0
            q=run(k,c,s,stamp)
            assert torch.equal(q.view(torch.int16),d["down"].view(torch.int16))
            del q
            row["checks"][k]=dict(bitwise=True,bytes=c.numel()+4*s.numel())
            for task,hd in stamp.items():
                code=binary_id(hd)
                assert r["binaries"].setdefault(k+"_"+task,code)==code
                if code["sha256"] not in r["isa"]: r["isa"][code["sha256"]]=inspect(hd)
        for op in ("encode","down","chain"):
            def fn(k):
                if op=="encode":return encode(h,k)
                if op=="down":return run(k,*prepared[k])
                return run(k,*encode(h,k))
            rec,values=paired({k:lambda name=k:fn(name) for k in CASES},
                              rounds=r["rounds"],burst=args.burst)
            for k,v in values.items():
                if op=="encode":
                    assert all(torch.equal(a,b) for a,b in zip(v,prepared[k],strict=True))
                else:
                    assert torch.equal(v.view(torch.int16),d["down"].view(torch.int16))
            del values
            print("M43",op,d["call"],rec["median_us"],flush=True)
            row[op]=rec
        r["tests"].append(row)
        del d,prepared,h
    r["verified"]=True
    Path("ffn-slices.json").write_text(json.dumps(r,allow_nan=False)+"\n")
