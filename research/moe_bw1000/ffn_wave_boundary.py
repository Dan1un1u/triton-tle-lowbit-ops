"""External FP16 SwiGLU diagnostic only. A wave owns one routed row, with no LDS."""
import ctypes as ct
import json
from pathlib import Path

import torch

from bench_five import paired
from ffn_native import library
from ffn_public_step import certify
from moe_replay import l2

MODES=("pair_shuffle","pair","wide","scalar","pair_stream","wide_stream",
       "wide_g2","wide_g8","add_pair","add_wide")


def diagnostic(d,inp,ref,fp16,n,burst):
    assert inp.dtype==torch.float16 and inp.is_contiguous() and inp.shape==(65536,1536)
    lib,sha=library("ffn_public_wave")
    fn=lib.ffn_public_wave
    fn.argtypes=[ct.c_void_p]*3+[ct.c_int]
    fn.restype=ct.c_int
    domain=certify(inp.device)
    gate,up=inp.float().chunk(2,dim=1)
    sum16=(gate+up).half()
    prod=(torch.nn.functional.silu(gate)*up).half().float()
    assert torch.isfinite(prod).all()
    step=prod.abs().amax(1,keepdim=True)*(1./127.)
    q=(prod/torch.where(step>0.,step,1.)).round().clamp(-127,127)
    restored=(q*step).half()
    del gate,up,prod,q
    target=ref()
    assert target.shape==(65536,768) and target.is_contiguous() and target.dtype==torch.float16

    def run(mode):
        y=torch.empty_like(target)
        err=fn(torch.cuda.current_stream().cuda_stream,inp.data_ptr(),y.data_ptr(),mode)
        assert err==0,(mode,err)
        return y

    def check(k,y):
        assert y.shape==target.shape and y.dtype==target.dtype and torch.isfinite(y).all()
        if k=="vendor": return None
        if k.startswith("add_"):
            assert torch.equal(y,sum16)
            return None
        diff=y.view(torch.int16)!=target.view(torch.int16)
        return dict(elements=int(diff.sum()),rows=int(diff.any(1).sum()),l2=l2(y,restored),
                    l2_from_control=l2(y,target),signed_zero=int((diff&(y==0.)&(target==0.)).sum()))

    tasks={"vendor":fp16,"triton":ref}
    scores={}
    for i,k in enumerate(MODES):
        f=lambda i=i:run(i)
        scores[k]=r=check(k,f())
        if not r or (not r["elements"] and r["l2"]<.01): tasks[k]=f
    scores.update(vendor=check("vendor",fp16()),triton=check("triton",target))
    assert scores["triton"]["l2"]<.01
    print("M244 exact candidates",d["call"],{k:v["elements"] for k,v in scores.items() if v},flush=True)
    times,out=paired(tasks,rounds=n,burst=burst)
    for k,y in out.items():
        assert check(k,y)==scores[k],k
    print("M244 times",d["call"],times["median_us"],flush=True)
    code=json.loads(Path("ffn_public_wave-build.json").read_bytes())
    assert code["binary"]==sha
    return dict(bytes=(inp.numel()+target.numel())*2,timing=times,code=code,scores=scores,domain=domain)
