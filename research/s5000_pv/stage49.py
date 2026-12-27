"""Stage-by-stage counterfactuals on the MP31 V path.

Disabling math or outputs changes the program. Only 'deployed' and 'joined'
make the entire representation. The other graphs are diagnostic only. Keep
the V buffer width, input page table and store addresses fixed for modes 1-5.
"""
from pathlib import Path
import argparse
import json
import math
import os
import hashlib

import torch
import triton
import triton.language as tl
from probe31 import verified, describe
from graph import read, time_graphs


@triton.jit
def _write(K,V,SK,SV,TBL,KL,VL,VT,KSL,T,
           LEN:tl.constexpr, KSTR:tl.constexpr, VSTR:tl.constexpr,
           KSSTR:tl.constexpr, VSSTR:tl.constexpr, LOGS:tl.constexpr,
           DO_K:tl.constexpr, MODE:tl.constexpr, B:tl.constexpr):
    pid = tl.program_id(0)
    h = pid % 4
    tile = pid // 4
    p = tile // (64 // B)
    src = tl.load(TBL+p)
    x = tile*B + tl.arange(0,B)
    t = x % 64
    f = tl.arange(0,128)
    dst = (x*4+h)[:,None]*128 + f[None,:]
    if DO_K:
        k = tl.load(K+src*KSTR+h*8192+t[:,None]*128+f[None,:])
        s = tl.load(SK+src*KSSTR+4*t+h)
        tl.store(KL+dst,k)
        tl.store(KSL+(4*p+h)*64+t,s*LOGS)
    if MODE > 0:
        c = tl.load(V+src*VSTR+h*8192+f[None,:]*64+t[:,None])
        if MODE == 1:
            low = c
            precise = c.to(tl.float16)
        else:
            a = c.to(tl.float32)
            if MODE >= 3:
                s0 = tl.load(SV+src*VSSTR+4*t+h)
                a = a*s0[:,None]
            if MODE >= 4:
                d = tl.load(T+512+128*h+f)
                if MODE == 5:
                    m = tl.load(T+128*h+f)
                    a = a-m[None,:]
                a = a/d[None,:]
            low = tl.minimum(448.,tl.maximum(-448.,a)).to(tl.float8e4nv).to(tl.int8,bitcast=True)
            precise = a.to(tl.float16)
        if p >= 1:
            tl.store(VL+dst,low)
        if (p < 1) | (p >= LEN//64-128):
            tl.store(VT+dst,precise)


def run_case(folder, ctx, layer):
    data=read(ctx,layer)
    w=verified(data,folder)
    assert w.epi and w.e4 and not w.major and w.block==16 and w.cols==128
    assert (w.prefix,w.suffix)==(1,0)
    key,value=w.k,w.v
    w.calibrate()
    w.stage()
    expected=[x.clone() for x in (w.key,w.scales,w.hist[1:],w.value[:1],w.value[-128:])]
    def check():
        for a,b in zip((w.key,w.scales,w.hist[1:],w.value[:1],w.value[-128:]),expected):
            assert torch.equal(a,b)
    def make(enable_k,mode,b=16):
        def launch():
            _write[(ctx*4//b,)](key.codes,value.codes,key.scales,value.scales,w.table,
                w.key,w.hist,w.value,w.scales,w.meta,ctx,
                key.codes.stride(0),value.codes.stride(0),key.scales.stride(0),
                value.scales.stride(0),w.scale*math.log2(math.e),enable_k,mode,b,num_warps=4)
        return launch
    def reset():
        w.key.zero_()
        w.hist.zero_()
        w.value.fill_(float("nan"))
        w.scales[:-1024].zero_()
    ops=dict(deployed=w.stage,key=make(True,0),raw=make(False,1),
             cast=make(False,2),restore=make(False,3),scale=make(False,4),
             center=make(False,5),joined=make(True,5))
    def separate():
        ops["key"]()
        ops["center"]()
    ops["separate"]=separate
    for b in (8,32,64):
        ops["joined"+str(b)]=make(True,5,b)
    for n in ops:
        if n in ("deployed","separate") or n.startswith("joined"):
            reset()
            ops[n]()
            check()
    stage=time_graphs(ops,121,9)
    # Amortize event and replay overhead. Repeated accesses to the same
    # fixture are hotter than layer interleaving in vLLM. Keep both reports.
    def chain(op):
        def body():
            for _ in range(24):
                op()
        return body
    group=time_graphs({key:chain(op) for key,op in ops.items()},49,7)
    group["per_pass_us"]={k:1.e3*v/24 for k,v in group["median_ms"].items()}
    group["chain_length"]=24
    # Test exact alternatives only inside the unchanged production history and
    # tail. Keep calibration metadata resident as it is after the first use.
    w.stage()
    y=torch.empty_like(w.q.codes,dtype=torch.bfloat16)
    def end(stage):
        def g():
            stage()
            w.launch(0,y)
            w.launch(1,y)
        return g
    full={n:end(op) for n,op in ops.items() if n in ("deployed","separate") or n.startswith("joined")}
    full["deployed"]()
    ref=y.clone()
    assert torch.isfinite(ref).all()
    for name,call in full.items():
        for _ in range(4):
            reset()
            call()
            check()
            assert torch.equal(ref,y),name
    result=time_graphs(full,61,6)
    print(layer,ctx,stage["median_ms"],result["median_ms"],flush=True)
    return dict(layer=layer,context=ctx,history=describe(w),
        digest=hashlib.sha256(ref.cpu().view(torch.uint8).numpy()).hexdigest(),
        stage=stage,chain=group,complete=result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    rows=[run_case(a.base,ctx,layer) for layer,ctx in
          ((47,32768),(26,16384),(26,24576),(26,32768))]
    with a.output.open("x") as f:
        json.dump(dict(gpu=os.environ["PV_GPU"],rows=rows),f,allow_nan=False)
