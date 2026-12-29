"""Attainable instruction rates, not nominal silicon limits or substitute model scores."""
from pathlib import Path
import ctypes as ct
import json

import torch

from bench_five import paired
from ffn_native import library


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
    methods={str(i):kernel(i) for i in (1,4,8,16,21,22)}
    checks={}
    certified={}
    for name,fn0 in methods.items():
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
            return dict(eager=eager,graph=errs,size=z.numel())
        obs=checks[name]=diagnostic()
        if obs["eager"]==0 and not any(obs["graph"]): certified[name]=fn0
        print("probe",name,obs,flush=True)
    Path("ffn-roof-proof.json").write_text(json.dumps(checks)+"\n")
    assert certified
    times,outs=paired(certified,rounds=report["rounds"],burst=args.burst)
    rates={}
    for name,y in outs.items():
        t=times["median_us"][name]
        if int(name)<20:
            assert bool((y==4*32*4096).all())
            ops=1280*4*4096*2*16*16*32
            rates[name]=dict(ops=ops,TOPs=ops/t/1.e6)
        else:
            if name=="22": assert torch.equal(y,b)
            else: assert torch.equal(y,b.view(-1,8,1024).sum(1,dtype=torch.int32).flatten())
            size=(b.numel()+y.numel())*4
            rates[name]=dict(bytes=size,GBs=size/t/1.e3)
    print("hardware probes",rates,flush=True)
    result=dict(dev=report["device"],bus=report["bus"],study=report["study"],code=sig,
                checks=checks,index=report["index"],timings=times,rates=rates,fragments=fragments,
                complete=len(certified)==len(methods),verified=True)
    Path("ffn-roof.json").write_text(json.dumps(result,allow_nan=False)+"\n")
