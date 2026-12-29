"""M32. Give a partially filled expert tile an independent loop in the same CTA grid."""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl

import ffn_candidate as cand
import ffn_ops as ops
from ffn_round import _bf, _inv
from ffn_isa import inspect
from moe_next import binary_id
from bench_five import paired


@triton.jit
def _block(X,W,S,U,O,Y,t,j,G:tl.constexpr,M:tl.constexpr,INV:tl.constexpr=9,
           SCALE:tl.constexpr=0,WRAP:tl.constexpr=False):
    n=t>>23
    e=(t>>16)&127
    start=t&65535
    i=tl.arange(0,M)
    r=start+i
    b=tl.arange(0,128)
    if G:
        if WRAP:
            # All 65536 rows exist before this dispatch. Excess rows are
            # independent contractions and cannot participate in any store.
            token=tl.load(O+(r&65535)).to(tl.int32)//8
        else:
            token=tl.load(O+r,i<n,0).to(tl.int32)//8
        col=(j//2)*256+(j%2)*64+b//64*128+b%64
        if SCALE & 1:
            sx=tl.load(S+token)
        if SCALE & 2:
            sw=tl.load(U+1536*e+col)
        k=tl.arange(0,64)
        ax=X+token[:,None]*2048+k[None,:]
        bw=W+e*1536*2048+((col//16)*(16*2048)+col%16*64)[None,:]+k[:,None]
        ag=tl.zeros((M,128),tl.int32)
        for u in range(0,2048,64):
            ag=tl.dot(tl.load(ax+u),tl.load(bw+u*16),ag,out_dtype=tl.int32)
        if not (SCALE & 1):
            sx=tl.load(S+token)
        if not (SCALE & 2):
            sw=tl.load(U+1536*e+col)
        mat=_bf(ag.to(tl.float32)*sx[:,None]*sw[None,:],True).to(tl.float32)
        gate,up=tl.split(tl.trans(tl.reshape(mat,(M,2,64)),(0,2,1)))
        z=_bf(gate*up*_inv(gate,S,INV),True)
        tl.store(Y+r[:,None]*768+j*64+tl.arange(0,64)[None,:],z,i[:,None]<n)
    else:
        row=(r&65535) if WRAP else tl.where(i<n,r,start)
        col=j*128+b
        if SCALE & 1:
            sx=tl.load(S+row)
        if SCALE & 2:
            sw=tl.load(U+2048*e+col)
        ax=X+row[:,None]*768+b[None,:]
        bw=W+e*2048*768+col[None,:]*768+b[:,None]
        ad=tl.zeros((M,128),tl.int32)
        for u in range(0,768,128):
            ad=tl.dot(tl.load(ax+u),tl.load(bw+u),ad,out_dtype=tl.int32)
        if not (SCALE & 1):
            sx=tl.load(S+row)
        if not (SCALE & 2):
            sw=tl.load(U+2048*e+col)
        v=_bf(ad.to(tl.float32)*sx[:,None]*sw[None,:],True)
        tl.store(Y+r[:,None]*2048+col[None,:],v,i[:,None]<n)


@triton.jit
def _partial(X,W,S,U,O,Word,Y,G:tl.constexpr,SMALL:tl.constexpr,FORK:tl.constexpr,
             INV:tl.constexpr=9,SCALE:tl.constexpr=0,WRAPPED:tl.constexpr=False):
    parts:tl.constexpr=12 if G else 16
    tile=tl.program_id(0)//parts
    j=tl.program_id(0)%parts
    t=tl.load(Word+tile)
    n=t>>23
    if n>0:
        if INV!=9 or SCALE!=0:
            tl.static_assert(FORK==0)
            tl.static_assert(SMALL==64 or SMALL==32)
            if n>SMALL:
                _block(X,W,S,U,O,Y,t,j,G,128,INV,SCALE,WRAPPED)
            else:
                _block(X,W,S,U,O,Y,t,j,G,SMALL,INV,SCALE,WRAPPED)
        elif SMALL==0:
            _block(X,W,S,U,O,Y,t,j,G,128,INV,SCALE,WRAPPED)
        elif SMALL==96:
            if n>64:
                _block(X,W,S,U,O,Y,t,j,G,128,INV,SCALE,WRAPPED)
            elif n>32:
                _block(X,W,S,U,O,Y,t,j,G,64,INV,SCALE,WRAPPED)
            else:
                _block(X,W,S,U,O,Y,t,j,G,32,INV,SCALE,WRAPPED)
        elif FORK==1:
            if n>SMALL:
                _block(X,W,S,U,O,Y,t,j,G,128,INV,SCALE,WRAPPED)
        elif FORK==2:
            if n<=SMALL:
                _block(X,W,S,U,O,Y,t,j,G,SMALL,INV,SCALE,WRAPPED)
        else:
            if n>SMALL:
                _block(X,W,S,U,O,Y,t,j,G,128,INV,SCALE,WRAPPED)
            else:
                _block(X,W,S,U,O,Y,t,j,G,SMALL,INV,SCALE,WRAPPED)


# Two references to the same JIT object. The live Down observer sees only the
# downstream invocation. Qwen Down needs no token permutation, so its fifth
# pointer repeats X and is unused in the specialization.
down_kernel=_partial


def adaptive(x,w,sx,sw,order,packet,gate,short,ptr=None,priority=False,inv=9,scale=0,wrap=False):
    assert short in (16,32,64,96)
    assert (gate and order is not None) or (not gate and order is None)
    if wrap:
        assert packet.numel()==ops.TILES
        if gate:
            assert order.is_contiguous() and order.numel()==65536
        else:
            assert x.shape==(65536,768) and sx.numel()==65536
    buf=torch.empty((65536,768 if gate else 2048),device=x.device,dtype=torch.bfloat16)
    op=_partial if gate else down_kernel
    kw={} if gate else dict(sched_latency="mmac5-ds6")
    if priority:
        kw=dict(kpack=2) if gate else dict(sched_latency="mmac5-ds10")
    h=op[(ops.TILES*(12 if gate else 16),)](
        x,w,sx,sw,order if gate else x,packet,buf,gate,short,0,inv,scale,wrap,
        num_warps=4 if gate else 8,num_stages=2,enable_fp_fusion=False,**kw)
    if ptr is not None: ptr["gate" if gate else "down"]=h
    return buf


def launch(d,gate,meta,k,ptr=None,stream=None):
    c,s=d["mid"],d["scale"]
    if k=="px27":
        if gate: return cand.project(d,meta,k,ptr)
        return cand.restore(c,s,d["dw"],d["dws"],meta,k,ptr)
    threshold={"fixed":0,"inline64":64,"inline32":32,"fork":64,"async":64}[k]
    x,w,sx,sw=(d["x"],d["w"],d["xs"],d["ws"]) if gate else (c,d["dw"],s,d["dws"])
    cfg={"num_stages":2,"num_warps":4 if gate else 8,"enable_fp_fusion":False}
    if not gate: cfg.update(sched_latency="mmac5-ds6")
    y=torch.empty((65536,768 if gate else 2048),dtype=torch.bfloat16,device=x.device)
    def run(fork):
        obj=_partial[(ops.TILES*(12 if gate else 16),)](
             x,w,sx,sw,d["order"],meta[2],y,gate,threshold,fork,**cfg)
        if ptr is not None: ptr[str(fork)]=obj
    if k=="async":
        current=torch.cuda.current_stream()
        assert current!=stream
        stream.wait_stream(current)
        run(1)
        with torch.cuda.stream(stream): run(2)
        current.wait_stream(stream)
    elif k=="fork":
        run(1)
        run(2)
    else:
        run(0)
    return y


def trial(paths,r,args,load):
    assert "px27" in r["arms"]
    stream=torch.cuda.Stream()
    r.update(diagnostic=True,meaning="Matched ready packet and equal work except masked rows.")
    names=["px27","fixed","inline64","inline32","fork","async"]
    def save(): Path("ffn-partial.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    for path in paths:
        d=load(path)
        row=dict(site=d["call"],checks={},load={})
        ref=ops.maps(d["counts"])
        meta=cand.mapped(ref,"px27")
        n=meta[2]>>23
        for m in [0,32,64]:
            row["load"][m]=dict(rows=int(torch.where(n>m,128,torch.where(n>0,m,0)).sum()),
                               short=int(((n>0)&(n<=m)).sum()))
        for label in ("gate","down"):
            stamp=r["binaries"].setdefault(label,{})
            gate=label=="gate"
            expected=ops.gate(d,ref) if gate else d["down"]
            fns={}
            for k in names:
                ptr={}
                sample=launch(d,gate,meta,k,ptr,stream)
                assert torch.equal(sample.view(torch.int16),expected.view(torch.int16)),(label,k)
                p={tag:binary_id(h) for tag,h in ptr.items()}
                assert stamp.setdefault(k,p)==p
                for key,h in ptr.items():
                    sha=p[key]["sha256"]
                    if sha not in r["isa"]: r["isa"][sha]=inspect(h)
                    assert r["isa"][sha]["static"].get("v_mmac_i32_16x16x32_i8",0)>0
                fns[k]=lambda v=k:launch(d,gate,meta,v,stream=stream)
            stats,out=paired(fns,rounds=r["rounds"],burst=args.burst)
            assert all(torch.equal(z.view(torch.int16),expected.view(torch.int16)) for z in out.values())
            row["checks"][label]=dict(exact=len(out))
            row[label]=stats
            print(label,d["call"],stats["median_us"],flush=True)
            del expected,out
        r["tests"].append(row)
        del d
        save()
    r["verified"]=True
    save()
