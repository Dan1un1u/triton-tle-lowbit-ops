"""M242. The row multiplier at RMSNorm exits differs from the SwiGLU step.

Check both exits on saved S296 residuals. Never use an unguarded version
for tiny nonzero peaks. Preserve the eight-way reduction and QKV panel.
"""
from pathlib import Path
import json

import torch
import triton
import triton.language as tl
from bench_five import paired
from ffn_isa import inspect
from ffn_pitch import _rmsnorm_pitch
from ffn_post import inputs
from mix_norm import _merged_norm, _parity_sum
from moe_next import binary_id


@triton.jit
def _cast(v,peak,Mode:tl.constexpr):
    f=127./tl.where(peak>0.,peak,1.)
    wpeak=peak.to(tl.int32,bitcast=True)
    ok=(wpeak==0)|((wpeak>=(9<<23))&(wpeak<0x7f800000))
    if ok:
        if Mode==1:
            # Baseline forces FP32 product rounding. Keep it.
            c=(v*f+12582912.).to(tl.int32,bitcast=True).to(tl.int8)
        else:
            # Round-away or round-down ONLY at the odd half represented
            # by half of the peak. Leave exact power-of-two factors intact.
            w=f.to(tl.int32,bitcast=True)
            direction=tl.where((peak*f)<127.,-16,16)
            bits=w+tl.where((w&0x7fffff)==0,0,direction)
            fp=bits.to(tl.float32,bitcast=True)
            c=tl.fma(v,fp,12582912.).to(tl.int32,bitcast=True).to(tl.int8)
    else:
        bounded=tl.maximum(-127.,tl.minimum(127.,v*f))
        c=((bounded+12582912.).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)
    return c


@triton.jit
def _check(Reference,Test,Diag,Mode:tl.constexpr):
    # Relative gap 1023 already rounds to zero (bound in M238).
    top=tl.program_id(0)
    index=tl.arange(0,2048)
    h=(top<<16).to(tl.float32,bitcast=True)
    j=tl.maximum(top-(index&1023),0)
    v=((j<<16)|((index>>10)<<31)).to(tl.float32,bitcast=True)
    rate=127./tl.where(h>0.,h,1.)
    x=tl.maximum(-127.,tl.minimum(127.,v*rate))
    ref=((x+12582912.).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)
    tl.store(Reference+top*2048+index,ref)
    c=_cast(v,h,Mode)
    tl.store(Test+top*2048+index,c)
    tl.store(Diag+top,(h*rate<127.).to(tl.int32))


@triton.jit
def _post(X,Residual,Gamma,Codes,Scale,Updated,Y,Mode:tl.constexpr):
    row=tl.program_id(0)
    j=tl.arange(0,2048)
    t=row*2048+j
    a=tl.load(X+t).to(tl.float32)+tl.load(Residual+t).to(tl.float32)
    tl.store(Updated+t,a.to(tl.bfloat16))
    inv=tl.rsqrt(tl.sum(a*a,0)*(1./2048.)+1.e-6)
    b=(a*inv).to(tl.bfloat16).to(tl.float32)
    y=(b*tl.load(Gamma+j).to(tl.float32)).to(tl.bfloat16)
    tl.store(Y+t,y)
    v=y.to(tl.float32)
    h=tl.max(tl.abs(v),0)
    c=_cast(v,h,Mode)
    tl.store(Codes+row*2112+j,c)
    tl.store(Scale+row,h*(1./127.))


@triton.jit
def _joint(Down,Weights,Order,Residual,Gamma,Skip,Codes,Scale,Factor:tl.constexpr,Mode:tl.constexpr):
    row=tl.program_id(0)
    route=row*8+tl.arange(0,8)
    r=tl.load(Order+route)
    p=tl.load(Weights+route).to(tl.float32)
    col=tl.arange(0,2048)
    down=tl.load(Down+r[:,None]*2048+col[None,:]).to(tl.float32)
    y=(_parity_sum(down*p[:,None],2048)*Factor).to(tl.bfloat16).to(tl.float32)
    t=row*2048+col
    a=y+tl.load(Residual+t).to(tl.float32)
    tl.store(Skip+t,a.to(tl.bfloat16))
    inv=tl.rsqrt(tl.sum(a*a,0)*(1./2048.)+1.e-6)
    b=(a*inv).to(tl.bfloat16).to(tl.float32)
    v=(b*tl.load(Gamma+col).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    h=tl.max(tl.abs(v),0)
    c=_cast(v,h,Mode)
    lo,hi=tl.split(tl.reshape(c.to(tl.uint8,bitcast=True),(1024,2)))
    packed=lo.to(tl.uint16)|(hi.to(tl.uint16)<<8)
    word=tl.arange(0,1024)
    plane=(row//256)*32+word//32
    dest=(plane*256+row%256)*32+word%32
    tl.store(Codes.to(tl.pointer_type(tl.uint16))+dest,packed,cache_modifier=".cs")
    tl.store(Scale+row,h*(1./127.))


def probe():
    n=32640
    a=torch.empty((n,2048),device="cuda",dtype=torch.int8)
    b=torch.empty_like(a)
    f=torch.empty(n,device="cuda",dtype=torch.int32)
    results={}
    for mode in (1,2):
        k=_check[(n,)](a,b,f,mode,num_warps=4,enable_fp_fusion=False)
        bad=(a!=b)
        num=int(bad.sum())
        roots=bad.any(1).nonzero().flatten()[:4].tolist()
        results[str(mode)]=dict(tested=n*2048,first=roots,mismatch=num,
             lower_significands=int(f[0x3f80:0x4000].sum()),image=binary_id(k))
        print("M242 grid",mode,results[str(mode)],flush=True)
    assert not results["1"]["mismatch"]
    return results


def study(paths,r,args,load):
    r.update(stage="M242",diagnostic=True,grid=probe(),same_pointers=True)
    modes={key:i for i,key in enumerate(("original","bounds","single")) if not i or not r["grid"][str(i)]["mismatch"]}
    for path in paths:
        d=load(path)
        row=dict(site=d["call"],exact=True)
        for which in (["post","joint"] if "next_gamma" in d else ["post"]):
            x,skip,g,_=inputs(d)
            code=torch.empty(8192,2112 if which=="post" else 2048,device="cuda",dtype=torch.int8)
            scale=torch.empty(8192,device="cuda",dtype=torch.float32)
            residual=torch.empty_like(x)
            y=torch.empty_like(x)
            if which=="post":
                params=(x,skip,g,code,scale,residual,y)
                actual=(code[:,:2048],scale,residual,y)
            else:
                params=(d["down"],d["weights"],d["inverse"],d["skip"],d["next_gamma"],residual,code,scale,d["factor"])
                actual=(code,scale,residual)
            opt=dict(num_warps=4,enable_fp_fusion=False)
            def call(i):
                if which=="post":
                    return _post[(8192,)](*params,i,**opt) if i else _rmsnorm_pitch[(8192,)](*params,2048,1.e-6,2112,**opt)
                return _joint[(8192,)](*params,i,num_stages=1,**opt) if i else _merged_norm[(8192,)](*params,6,True,num_stages=1,**opt)
            call(0)
            ref=[z.clone() for z in actual]
            if which=="post":
                assert torch.equal(ref[0],d["x"]) and torch.equal(ref[1],d["xs"].reshape(-1))
            fs={k:(lambda i=i:call(i)) for k,i in modes.items()}
            for k,f in fs.items():
                for z in actual:z.fill_(-128 if z.dtype==torch.int8 else float("nan"))
                h=f()
                key=which+"_"+k
                assert all(torch.equal(z.view(torch.uint8),old.view(torch.uint8)) for z,old in zip(actual,ref))
                if key not in r["isa"]:r["isa"][key]=inspect(h)
                assert r["binaries"].setdefault(key,binary_id(h))==binary_id(h)
            # The small wrapper returns only tensors to the graph harness.
            def trigger(fn):
                fn()
                return actual
            row[which]=paired({k:lambda f=f:trigger(f) for k,f in fs.items()},
                              rounds=r["rounds"],burst=args.burst)[0]
            assert all(torch.equal(z.view(torch.uint8),old.view(torch.uint8)) for z,old in zip(actual,ref))
            print("M242",d["call"],which,row[which]["median_us"],flush=True)
        r["tests"].append(row)
    r["verified"]=True
    with Path("ffn-norm-exit.json").open("x") as f:json.dump(r,f,allow_nan=False)
