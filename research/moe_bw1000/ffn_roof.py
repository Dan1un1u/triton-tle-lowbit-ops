"""Attainable instruction rates, not nominal silicon limits or substitute model scores."""
from pathlib import Path
import ctypes as ct
import json

import torch
import triton
import triton.language as tl

from bench_five import paired
from ffn_native import library
from ffn_isa import inspect


@triton.jit
def _repeat(A,B,Y,R,H:tl.constexpr,W:tl.constexpr,L:tl.constexpr,SUM:tl.constexpr):
    # Two small matrices fit in the on-chip cache. K repeats cyclically, preserving
    # the dot dependency. The dynamic count prevents compile-time specialization.
    i=tl.arange(0,H)
    j=tl.arange(0,W)
    l=tl.arange(0,L)
    a=tl.load(A+i[:,None]*L+l[None,:])
    b=tl.load(B+j[:,None]*L+l[None,:])
    c=tl.zeros((H,W),tl.int32)
    for k in range(R):
        c=tl.dot(a,tl.trans(b),c,out_dtype=tl.int32)
    pid=tl.program_id(0)
    if SUM:
        tl.store(Y+pid*H+i,tl.sum(c,axis=1))
    else:
        tl.store(Y+pid*H*W+i[:,None]*W+j[None,:],c)


def run(report,args):
    lib,sig=library("ffn_roof")
    fn=lib.ffn_roof
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_int
    raw=torch.randint(-127,128,(32,64),generator=torch.Generator().manual_seed(296),dtype=torch.int8)
    mat=raw.cuda()
    want=raw[:16].int()@raw[16:].int().T
    lane=torch.arange(64)
    patterns={"interleaved":lane[:,None]//16+4*torch.arange(4),
              "contiguous":4*(lane[:,None]//16)+torch.arange(4)}
    fragments={}
    for mode in (23,24):
        output=torch.empty((64,4),device="cuda",dtype=torch.int32)
        assert not fn(torch.cuda.current_stream().cuda_stream,mode,mat.data_ptr(),output.data_ptr())
        got=output.cpu()
        err={key:int((got!=want[(lane%16)[:,None],cols]).sum()) for key,cols in patterns.items()}
        fragments[mode]=err
        print("register mapping",mode,err,flush=True)
    Path("ffn-fragments.json").write_text(json.dumps(fragments)+"\n")
    assert fragments[23]["interleaved"]==fragments[24]["contiguous"]==0
    a=torch.full((1<<27,),0x01010101,device="cuda",dtype=torch.int32)
    b=torch.randint(-(1<<30),1<<30,a.shape,device=a.device,dtype=a.dtype)
    def kernel(mode):
        def inner():
            x=a if mode<20 else b
            n={21:1<<24,22:1<<27}.get(mode,1280*256)
            y=x.new_empty((n,))
            ret=fn(torch.cuda.current_stream().cuda_stream,mode,x.data_ptr(),y.data_ptr())
            if ret: raise RuntimeError(f"probe launch failed {ret}")
            return y
        return inner
    methods={str(i):kernel(i) for i in (1,4,8,16,11,12,13,14,15,21,22)}
    banks=torch.randint(-15,16,(2,128,64),generator=torch.Generator().manual_seed(296),dtype=torch.int8)
    cpu_product=banks[0].int()@banks[1].int().T
    left,right=banks.cuda().unbind()
    record={}
    def mmac(t):
        def launch():
            store=t==31
            y=torch.empty((1280,128,128) if store else (1280,128),device="cuda",dtype=torch.int32)
            k=_repeat[(1280,)](left,right,y,128,128,128,64,not store,
                               num_warps=4,num_stages=2,enable_fp_fusion=False)
            assert record.setdefault(t,k) is k
            return y
        return launch
    for t in (31,32): methods[str(t)]=mmac(t)
    checks={}
    certified={}
    for name,fn0 in methods.items():
        if name in ("31","32"):
            expected=cpu_product if name=="31" else cpu_product.sum(1,dtype=torch.int32)
            expected=(expected*128).cuda()
        else:
            expected=(4*32*4096 if int(name)<20 else b if name=="22" else
                      b.view(-1,8,1024).sum(1,dtype=torch.int32).flatten())
        def diagnostic():
            y=fn0()
            eager=int((y!=expected).sum())
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph): z=fn0()
            errs=[]
            for _ in range(3):
                graph.replay()
                errs.append(int((z!=expected).sum()))
            return dict(eager=eager,graph=errs,size=z.numel(),
                        observed_range=[int(z.min()),int(z.max())] if int(name)<20 else None)
        obs=checks[name]=diagnostic()
        if obs["eager"]==0 and not any(obs["graph"]): certified[name]=fn0
        print("probe",name,obs,flush=True)
    Path("ffn-roof-proof.json").write_text(json.dumps(checks)+"\n")
    assert certified
    times,outs=paired(certified,rounds=report["rounds"],burst=args.burst)
    rates={}
    for name,y in outs.items():
        t=times["median_us"][name]
        if name in ("31","32"):
            want=cpu_product if name=="31" else cpu_product.sum(1,dtype=torch.int32)
            assert bool((y==(want*128).cuda()).all())
            code=inspect(record[int(name)])
            assert code["static"].get("v_mmac_i32_16x16x32_i8",0)>=32
            ops=1280*2*128*128*64*128
            rates[name]=dict(ops=ops,TOPs=ops/t/1.e6,isa=code)
        elif int(name)<20:
            assert bool((y==4*32*4096).all())
            ops=1280*4*4096*2*16*16*32
            rates[name]=dict(ops=ops,TOPs=ops/t/1.e6)
        else:
            if name=="22": assert torch.equal(y,b)
            else: assert torch.equal(y,b.view(-1,8,1024).sum(1,dtype=torch.int32).flatten())
            size=(b.numel()+y.numel())*4
            rates[name]=dict(bytes=size,GBs=size/t/1.e3)
    print("hardware probes",{k:v.get("TOPs",v.get("GBs")) for k,v in rates.items()},flush=True)
    result=dict(dev=report["device"],bus=report["bus"],study=report["study"],code=sig,
                checks=checks,index=report["index"],timings=times,rates=rates,fragments=fragments,
                complete=len(certified)==len(methods),
                verified=all(k in rates for k in ("31","32","21","22")))
    Path("ffn-roof.json").write_text(json.dumps(result,allow_nan=False)+"\n")
