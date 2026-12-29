"""M48. Whole-row INT8 encoding by the CTA that retires a 12-way producer.
No CTA polls its siblings. A complete tile has exactly twelve releases. A fresh
counter is part of every graph invocation, including the controls that use it.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl

from portable.swiglu import _swiglu_round_codes
from ffn_partial import _block
from ffn_isa import inspect
from moe_next import binary_id
from bench_five import paired
import ffn_candidate as cand
import ffn_ops as ops


@triton.jit
def _encode_range(H,C,S,base,n,R:tl.constexpr):
    for i in tl.range(0,n,R,num_stages=1):
        r=i+tl.arange(0,R)
        col=tl.arange(0,1024)
        mask=(r[:,None]<n)&(col[None,:]<768)
        offset=(base+r)[:,None]*768+col[None,:]
        h=tl.load(H+offset,mask,0.,cache_modifier=".cg").to(tl.float32)
        step=tl.max(tl.abs(h),1)*(1./127.)
        safe=tl.where(step>0.,step,1.)
        inv=1./safe
        q=h*inv[:,None]
        z=tl.fma(tl.fma(-q,safe[:,None],h),inv[:,None],q)
        tl.store(C+offset,_swiglu_round_codes(z),mask)
        tl.store(S+base+r,step,r<n)


@triton.jit
def _retire(X,W,S,U,O,Packet,H,C,Scale,Done,R:tl.constexpr):
    tile=tl.program_id(0)//12
    j=tl.program_id(0)%12
    t=tl.load(Packet+tile)
    n=t>>23
    if n>0:
        if n>64:
            _block(X,W,S,U,O,H,t,j,True,128)
        else:
            _block(X,W,S,U,O,H,t,j,True,64)
        if R>=0:
            # On gfx936 the device atomic is issued by only one lane of wave
            # zero. A workgroup barrier by itself waits for LDS, not all four
            # waves' outstanding vector stores. Drain them before publication.
            inc=tl.inline_asm_elementwise("s_waitcnt vmcnt(0)\n\tv_mov_b32 $0, 1",
                    constraints="=v,v,~{memory}",args=[tile],dtype=tl.int32,
                    is_pure=False,pack=1)
            tl.debug_barrier()
            landed=tl.atomic_add(Done+tile,inc,sem="acq_rel",scope="gpu")
            if R>0:
                if landed==11:
                    _encode_range(H,C,Scale,t&65535,n,R)


def run(d,meta,mode,stamp=None,prefill=None):
    stamp={} if stamp is None else stamp
    # paired captures only tensors. The reference has no counter, and no
    # allocation or memset for the counter should enter the reference graph.
    done=meta[2][:0]
    if mode=="separate":
        h=cand.project(d,meta,"g41",stamp)
    else:
        h=torch.empty_like(d["mid"],dtype=torch.bfloat16)
        c=torch.empty_like(d["mid"])
        s=torch.empty_like(d["scale"])
        done=torch.zeros(ops.TILES,device=c.device,dtype=torch.int32)
        if prefill is not None:
            h.fill_(float("nan"))
            c.fill_(prefill)
            s.fill_(float("nan"))
        opt={"plain":-1,"publish":0,"last4":4,"last8":8,"last16":16}
        k=_retire[(ops.TILES*12,)](d["x"],d["w"],d["xs"],d["ws"],d["order"],
                   meta[2],h,c,s,done,opt[mode],num_warps=4,num_stages=2,enable_fp_fusion=False,kpack=2)
        stamp["gate"]=k
    if not mode.startswith("last"):
        c,s=ops.encode(h,stamp)
    return h,c,s,done


def study(paths,r,args,load):
    r.update(diagnostic=True,meaning="Gate, SwiGLU, full-row code and scale, counter init if allocated.")
    modes=["separate","plain","publish","last4","last8","last16"]
    for path in paths:
        d=load(path)
        ref=ops.maps(d["counts"])
        truth=ops.gate(d,ref)
        meta=cand.mapped(ref,"g41")
        active=(meta[2]>0).int()*12
        def check(a,k):
            h,c,s,done=a
            assert torch.equal(h.view(torch.int16),truth.view(torch.int16)),k
            assert torch.equal(c,d["mid"]) and torch.equal(s.view(torch.int32),d["scale"].view(torch.int32)),k
            if k not in ("separate","plain"): assert torch.equal(done,active)
        for k in modes:
            ptr={}
            check(run(d,meta,k,ptr,-128),k)
            stamp={name:binary_id(code) for name,code in ptr.items()}
            assert r["binaries"].setdefault(k,stamp)==stamp
            for name,code in ptr.items():
                sha=stamp[name]["sha256"]
                if sha not in r["isa"]: r["isa"][sha]=inspect(code)
            if k.startswith("last"):
                for t in range(8): check(run(d,meta,k,prefill=t+1),k)
        fs={k:lambda m=k:run(d,meta,m) for k in modes}
        rec,raw=paired(fs,rounds=r["rounds"],burst=args.burst)
        for k,result in raw.items(): check(result,k)
        r["tests"].append(dict(site=d["call"],gate_encode=rec,checks=dict(exact=True,poisoned=9)))
        print("M48 gate+encode",d["call"],rec["median_us"],flush=True)
        del d,truth,raw,result
    r["verified"]=True
    Path("ffn-retire.json").write_text(json.dumps(r,allow_nan=False)+"\n")
