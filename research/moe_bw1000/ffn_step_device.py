"""M222. Share the S296 half-tie decision across a 768-wide BF16 row.

Diagnostic candidates, W8A8 only. No use on unknown rows until the guarded
path and all exactness tests are verified. The scale is unchanged.
"""
import json
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from bench_five import paired
from ffn_isa import inspect
from ffn_pitch_live import prepare
from ffn_dw_live import pack_checked
from ffn_candidate import project, mapped, restore
from ffn_native import bucket
from portable.swiglu import _swiglu_round_codes
from moe_next import binary_id
import ffn_ops as ops
import ffn_step_proof as proof


@triton.jit
def _factor(step):
    w=step.to(tl.int32,bitcast=True)
    # Low byte of 127*t is the signed residual for a<254.
    # For the two largest significands the residual is either 0 or -2.
    half=(((w&255)*127).to(tl.int8).to(tl.int32))>(32+((w>>18)&31))
    inc=tl.where((w&0x7fffff)==0,0,tl.where(half,-16,16))
    r=tl.inline_asm_elementwise("v_rcp_f32 $0, $1",constraints="=v,v",
                               args=[step],dtype=tl.float32,is_pure=True,pack=1)
    return (r.to(tl.int32,bitcast=True)+inc).to(tl.float32,bitcast=True)


@triton.jit
def _flush(v,m):
    # One FP32 rounding. The bias 0x4b400000 has a zero low byte.
    return tl.fma(v,m[:,None],12582912.).to(tl.int32,bitcast=True).to(tl.int8)


@triton.jit
def _old(v,safe):
    inv=1./safe
    q=v*inv[:,None]
    return _swiglu_round_codes(tl.fma(tl.fma(-q,safe[:,None],v),inv[:,None],q))


@triton.jit
def _eligible(a):
    bits=a.to(tl.int32,bitcast=True)
    return (bits==0)|((bits>=(9<<23))&(bits<0x7f800000))


@triton.jit
def _stored(Y,C,S,Rows:tl.constexpr,Guard:tl.constexpr):
    r=tl.program_id(0)*Rows+tl.arange(0,Rows)
    k=tl.arange(0,1024)
    off=r[:,None]*768+k[None,:]
    v=tl.load(Y+off,k[None,:]<768,0).to(tl.float32)
    h=tl.max(tl.abs(v),1)
    step=h*(1./127.)
    safe=tl.where(step>0.,step,1.)
    tl.store(S+r,step)
    if Guard:
        if tl.min(_eligible(h).to(tl.int32),0)>0:
            y=_flush(v,_factor(safe))
        else:
            y=_old(v,safe)
    else:
        y=_flush(v,_factor(safe))
    tl.store(C+off,y,k[None,:]<768)


@triton.jit
def _three(Y,C,S,Rows:tl.constexpr,Fast:tl.constexpr):
    r=tl.program_id(0)*Rows+tl.arange(0,Rows)
    off=r[:,None]*768+tl.arange(0,256)[None,:]
    a=tl.load(Y+off).to(tl.float32)
    b=tl.load(Y+off+256).to(tl.float32)
    c=tl.load(Y+off+512).to(tl.float32)
    h=tl.max(tl.maximum(tl.abs(a),tl.maximum(tl.abs(b),tl.abs(c))),1)
    step=h*(1./127.)
    safe=tl.where(step>0.,step,1.)
    tl.store(S+r,step)
    if Fast:
        m=_factor(safe)
        tl.store(C+off,_flush(a,m))
        tl.store(C+off+256,_flush(b,m))
        tl.store(C+off+512,_flush(c,m))
    else:
        tl.store(C+off,_old(a,safe))
        tl.store(C+off+256,_old(b,safe))
        tl.store(C+off+512,_old(c,safe))


@triton.jit
def _inspect(S,F):
    i=tl.program_id(0)*256+tl.arange(0,256)
    s=tl.load(S+i)
    tl.store(F+i,_factor(tl.where(s>0.,s,1.)))


VARIANTS=("issue","biased","guarded","dense","both")


def coded(h,key,handles=None):
    assert key in VARIANTS
    if key=="issue":
        return ops.encode(h,handles)
    assert h.shape==(65536,768) and h.is_contiguous() and h.dtype==torch.bfloat16
    c=torch.empty_like(h,dtype=torch.int8)
    s=h.new_empty((65536,),dtype=torch.float32)
    fn=_stored if key in ("biased","guarded") else _three
    k=fn[(4096,)](h,c,s,16,key in ("guarded","both"),num_warps=4,
                  num_stages=1,enable_fp_fusion=False)
    if handles is not None:
        handles[key]=k
        assert not k.n_spills,key
    return c,s


def grid(report,ptr):
    result=proof.prove()
    ref=np.empty((128,1153),dtype=np.int8)
    for a in range(128,256):
        for off in range(1153):
            b=128+((a-off)&127)
            d=(b-a+off)//128
            ref[a-128,off]=proof.quotient(b,d,proof.steps(a))
    assert np.all(ref[:,0]==127) and np.all(ref[:,-1]==0)
    peak=np.arange(proof.LO*128,proof.HI*128,dtype=np.int32)
    n=len(peak)
    w=np.r_[peak,peak]
    lower=[]; upper=[]
    for start in (0,767):
        raw=np.zeros((65536,768),np.int16)
        want=np.zeros((65536,768),np.int8)
        width=min(767,1153-start)
        cols=np.arange(start,start+width)[None,:]
        raw[:2*n,0]=w
        raw[:2*n,1:1+width]=w[:,None]-cols
        raw[n:2*n,:1+width]|=np.int16(-32768)
        want[:2*n,0]=127
        want[:2*n,1:1+width]=ref[(w&127)[:,None],cols]
        want[n:2*n]*=-1
        x=torch.from_numpy(raw).cuda().view(torch.bfloat16)
        expected=torch.from_numpy(want).cuda()
        source=None
        for key in VARIANTS:
            code,step=coded(x,key,ptr)
            bad=int(torch.count_nonzero(code!=expected))
            assert bad==0,(start,key,bad)
            if source is None:
                source=step
            assert torch.equal(step.view(torch.int32),source.view(torch.int32)),key
        if start==0:
            f=torch.empty_like(step)
            ptr["inspect"]=_inspect[(256,)](step,f,num_warps=4,enable_fp_fusion=False)
            for word,y,z in zip(w,step.view(torch.int32).cpu().tolist(),
                               f.view(torch.int32).cpu().tolist()):
                error=proof.check(int(word),y,z)
                (lower if error<0 else upper).append(float(error))
        del code,x,source,step,raw,want,expected
    assert len(lower)==2*len(result["downward"])*(proof.HI-proof.LO)
    assert len(lower)+len(upper)==2*n
    # Deliberately mix an out-of-range (but finite) row with ordinary rows.
    mixed=torch.zeros((65536,768),dtype=torch.bfloat16,device="cuda")
    mixed[:,:2]=torch.tensor([1.,.5],dtype=torch.bfloat16,device="cuda")
    mixed[1::32,:2]=torch.tensor([2.**-119,2.**-120],dtype=torch.bfloat16,device="cuda")
    a,b=coded(mixed,"issue")
    c,d=coded(mixed,"guarded")
    assert torch.equal(a,c) and torch.equal(b,d)
    result.update(bf16_peaks=n,signed_pairs=2*n*1153,range_exponents=[proof.LO-127,proof.HI-128],
                  zero_rows=2*(65536-2*n),guard_fallback_ctas=2048,
                  factor_interval=[min(lower),max(upper)],differences=0)
    print("M222",result,flush=True)
    report["arithmetic"]=result


def study(paths,report,args,load,oracle,check):
    from ffn_compiler_ab import code_hash
    from ffn_issue_live import TWO_SLOT
    assert args.burst==3 and report["rounds"]>=19
    report.update(stage="M222",diagnostic=True,unguarded=["biased","both"],
                  variants=VARIANTS,burst=args.burst)
    ptr={}
    grid(report,ptr)
    for path in paths:
        d=load(path)
        ref=oracle(d)
        a=prepare(d,"p_u1",{})
        a["dw"]=pack_checked(d["dw"],60)
        seq=mapped(ops.maps(d["counts"]),"p_u1")
        h=project(a,seq,"p_issue",ptr)
        peaks=h.abs().amax(1).float()
        assert torch.isfinite(peaks).all()
        small=int(((peaks>0)&(peaks<2.**-118)).sum())
        assert small==0
        row=dict(site=d["call"],below_range=small,zero_rows=int((peaks==0).sum()),checks={})
        for key in VARIANTS:
            c,s=coded(h,key,ptr)
            y=restore(c,s,a["dw"],a["dws"],seq,"p_u1",ptr)
            z=ops.merge(y,d["weights"],d["inverse"],d["factor"])
            err=check(d,ref,(c,s,y,z))
            assert err["exact"] and err["ok"],(key,err)
            row["checks"][key]=err
            del c,s,y,z
        def whole(key):
            order,_,inv,_,_,pack=bucket(d["ids"],2)
            tile=(None,None,pack)
            v=project(dict(a,order=order),tile,"p_issue",{})
            c,s=coded(v,key)
            y=restore(c,s,a["dw"],a["dws"],tile,"p_u1")
            return ops.merge(y,d["weights"],inv,d["factor"])
        for name,fn in (("encode",lambda key:coded(h,key)),("from_topk",whole)):
            rec,outs=paired({k:lambda k=k:fn(k) for k in VARIANTS},rounds=report["rounds"],burst=args.burst)
            for key,v in outs.items():
                if name=="encode":
                    assert torch.equal(v[0],d["mid"]) and torch.equal(v[1],d["scale"]),key
                else:
                    assert torch.equal(v.view(torch.int16),d["out"].view(torch.int16)),key
            del outs,v
            row[name]=rec
        row["timed_output_exact"]=True
        print("M222",row["site"],row["encode"]["median_us"],row["from_topk"]["median_us"],flush=True)
        code={k:code_hash(v.asm["hsaco"]) for k,v in ptr.items()}
        assert code["gate"]==TWO_SLOT
        assert report.setdefault("text",code)==code
        ids={k:binary_id(v) for k,v in ptr.items()}
        if not report["tests"]:
            report["binaries"]=ids
            report["isa"]={k:inspect(v) for k,v in ptr.items()}
        assert ids==report["binaries"]
        report["tests"].append(row)
        del a,h,d,ref
    report["verified"]=True
    with Path("ffn-step.json").open("x") as f:
        json.dump(report,f,allow_nan=False)
