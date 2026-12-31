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
       "wide_g2","wide_g8","add_pair","add_wide","add_stream","io_stream","add_io")
# At 256 threads per CTA these caps correspond to 24, 16 and 12 waves.
LAUNCH={k:(i,0) for i,k in enumerate(MODES)}
for i in (4,10,11,12):
    for key,lds in (("six",10752),("four",16384),("three",20480)):
        LAUNCH[MODES[i]+"_"+key]=(i,lds)


# M257. Hold occupancy, external layout, arithmetic contract and cache
# hints constant. Change only the code restoration or activation epilogue.
for i,mode in enumerate(("unbias","negative","unbias_negative","upper","combined"),13):
    LAUNCH[mode+"_four"]=(i,16384)
for i,mode in ((11,"io_stream"),(12,"add_io"),(17,"combined")):
    LAUNCH[mode+"_five"]=(i,12800)
LAUNCH["combined_three"]=(17,20480)
LAUNCH["affine_four"]=(18,16384)
LAUNCH["affine_mix_four"]=(19,16384)
LAUNCH["direct_four"]=(20,16384)
LAUNCH["direct_mix_four"]=(21,16384)


def finite_outlets(lib,device):
    sweep=lib.ffn_public_affine
    sweep.argtypes=[ct.c_void_p,ct.c_void_p]
    sweep.restype=ct.c_int
    result=torch.zeros(6,dtype=torch.int32,device=device)
    status=sweep(torch.cuda.current_stream().cuda_stream,result.data_ptr())
    assert status==0
    mixed,ordinary,cases,unsafe,tiny,gates=result.tolist()
    assert cases==31743*255+1 and gates==63488
    return dict(plain_errors=ordinary,mix_errors=mixed,codes=cases,
                unsafe=unsafe,tiny=tiny,gates=gates)


def external(name,inp,verified):
    """Full FP16 interface, including code recovery. Never used by the vLLM runner."""
    assert inp.is_contiguous() and inp.shape==(65536,1536) and inp.dtype==torch.float16
    assert name in ("combined_four","direct_four","affine_mix_four","direct_mix_four")
    idx,size=LAUNCH[name]
    lib,digest=library("ffn_public_wave")
    code=json.loads(Path("ffn_public_wave-build.json").read_bytes())
    assert digest==code["binary"]
    fn=lib.ffn_public_wave
    fn.argtypes=[ct.c_void_p]*3+[ct.c_int,ct.c_int]
    fn.restype=ct.c_int
    cap=lib.ffn_public_limit
    cap.argtypes=[ct.c_int,ct.c_int]
    cap.restype=ct.c_int
    blocks=cap(idx,size)
    assert blocks==4 and size==16384
    sweep=finite_outlets(lib,inp.device)
    if idx in (19,21):assert sweep["mix_errors"]==0
    if idx in (20,21):assert sweep["unsafe"]==0
    def run():
        y=torch.empty_like(verified)
        status=fn(torch.cuda.current_stream().cuda_stream,inp.data_ptr(),y.data_ptr(),idx,size)
        assert status==0
        return y
    assert verified.is_contiguous() and verified.dtype==torch.float16 and verified.shape==(65536,768)
    assert torch.equal(run().view(torch.int16),verified.view(torch.int16))
    return run,dict(name=name,mode=idx,lds=size,blocks=blocks,bytes=288*1024**2,
                    sha256=digest,source=code["source"],isa=code["isa"],finite=sweep)


def diagnostic(d,inp,ref,fp16,n,burst):
    assert inp.dtype==torch.float16 and inp.is_contiguous() and inp.shape==(65536,1536)
    lib,sha=library("ffn_public_wave")
    fn=lib.ffn_public_wave
    fn.argtypes=[ct.c_void_p]*3+[ct.c_int,ct.c_int]
    fn.restype=ct.c_int
    cap=lib.ffn_public_limit
    cap.argtypes=[ct.c_int,ct.c_int]
    cap.restype=ct.c_int
    limits={}
    for key,(idx,size) in LAUNCH.items():
        if idx!=4 and not 10<=idx<=21:continue
        blocks=cap(idx,size)
        assert 0<blocks<=10 and blocks*size<=65536
        limits[key]=dict(mode=idx,dynamic=size,blocks=blocks,waves=blocks*4)
    domain=certify(inp.device)
    affine=finite_outlets(lib,inp.device)
    ordinary,mixed,unsafe=(affine[k] for k in ("plain_errors","mix_errors","unsafe"))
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

    def run(mode,reservation):
        y=torch.empty_like(target)
        err=fn(torch.cuda.current_stream().cuda_stream,inp.data_ptr(),y.data_ptr(),mode,reservation)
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
    for k,(i,size) in LAUNCH.items():
        f=lambda i=i,size=size:run(i,size)
        scores[k]=r=check(k,f())
        approved=not ((i==18 and ordinary) or (i in (19,21) and mixed) or (i>=20 and unsafe))
        if approved and (not r or (not r["elements"] and r["l2"]<.01)): tasks[k]=f
    scores.update(vendor=check("vendor",fp16()),triton=check("triton",target))
    assert scores["triton"]["l2"]<.01
    print("M244 exact candidates",d["call"],{k:v["elements"] for k,v in scores.items() if v},flush=True)
    times,out=paired(tasks,rounds=n,burst=burst)
    for k,y in out.items():
        assert check(k,y)==scores[k],k
    print("M244 times",d["call"],times["median_us"],flush=True)
    code=json.loads(Path("ffn_public_wave-build.json").read_bytes())
    assert code["binary"]==sha
    return dict(bytes=(inp.numel()+target.numel())*2,limits=limits,timing=times,code=code,
                scores=scores,domain=domain,affine=affine)
