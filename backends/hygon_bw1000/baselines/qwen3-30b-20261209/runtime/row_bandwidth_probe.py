"""Measure vectorized FP16 row operators on the same BW1000 card."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.runtime.errors import HSACOError

from bench_five import DEVICE, FP16, paired, rms_reference, validate
from row_kernels import rmsnorm_rows, swiglu_rows


@triton.jit
def _silu_rows(X, Out, ELEMENTS: tl.constexpr, TILE: tl.constexpr,
                     SLICED: tl.constexpr, EXACT: tl.constexpr, READ: tl.constexpr, WRITE: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, TILE)
    if SLICED:
        row = (pid // 3) * (TILE // 256) + lane // 256
        col = pid % 3 * 256 + lane % 256
        offset = row * 768 + col
    else:
        offset = pid * TILE + lane
        row = offset // 768
    src = offset + row * 768
    ok = offset < ELEMENTS
    g = tl.load(X + src, ok, 0, cache_modifier=READ).to(tl.float32)
    u = tl.load(X + src + 768, ok, 0, cache_modifier=READ).to(tl.float32)
    denominator = 1.0 + tl.exp(-g)
    inv = tl.div_rn(1.0, denominator) if EXACT else 1.0 / denominator
    y = (g * u) * inv
    tl.store(Out + offset, y, ok, cache_modifier=WRITE)


@triton.jit
def _stream_rms(X, Gamma, Out, ROWS: tl.constexpr, TILE: tl.constexpr,
                READ: tl.constexpr, WRITE: tl.constexpr, SERIAL: tl.constexpr):
    col = tl.arange(0, 2048)
    gamma = tl.load(Gamma + col).to(tl.float32)
    for begin in range(tl.program_id(0) * TILE, ROWS, tl.num_programs(0) * TILE):
        if SERIAL:
            for i in tl.static_range(TILE):
                off = (begin + i) * 2048 + col
                x = tl.load(X + off, cache_modifier=READ).to(tl.float32)
                inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 2048.0) + 1.0e-6)
                unit = (x * inv).to(tl.float16).to(tl.float32)
                tl.store(Out + off, unit * gamma, cache_modifier=WRITE)
        else:
            row = begin + tl.arange(0, TILE)
            off = row[:, None] * 2048 + col[None, :]
            x = tl.load(X + off, cache_modifier=READ).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / 2048.0) + 1.0e-6)
            unit = (x * inv[:, None]).to(tl.float16).to(tl.float32)
            tl.store(Out + off, unit * gamma[None, :], cache_modifier=WRITE)


def compare(label, fp16, common, candidate, reference):
    try:
        result, out = paired({"fp16": fp16, "common": common, "hcu": candidate}, burst=4, rounds=7)
        l2 = validate(label, out["hcu"], reference)
        result.update(l2=l2, speedup=result["median_us"]["fp16"]/result["median_us"]["hcu"])
    except (RuntimeError, ValueError, triton.CompilationError, HSACOError) as e:
        result = {"error": str(e)}
    print("ROW_BANDWIDTH", label, json.dumps({k:v for k,v in result.items() if k!="samples_us"}), flush=True)
    return result


def rms():
    from vllm import _custom_ops

    rng=torch.Generator().manual_seed(7042)
    host=torch.randn((8192,2048),generator=rng,dtype=FP16)
    host[0].zero_()
    gain=torch.linspace(.7,1.3,2048).half()
    x,gamma=host.to(DEVICE),gain.to(DEVICE)
    targets=[torch.empty_like(x) for _ in range(3)]
    ref=rms_reference(host,gain)

    def fp16():
        _custom_ops.rms_norm(targets[0],x,gamma,1.0e-6)
        return targets[0]

    def common():
        rmsnorm_rows[(8192,)](x,gamma,targets[1],targets[1],8192,2048,1,1.0e-6,False,
                              num_warps=4,enable_fp_fusion=False)
        return targets[1]

    result={}
    for tile,warps,blocks,serial,read,write in (
        (1,4,8192,False,"",""), (1,4,1280,False,"",""),
        (2,4,1024,True,"",""), (4,4,640,True,"",""),
        (4,4,640,False,"",""), (8,4,640,False,"",""),
        (8,4,320,True,"",""), (4,2,640,True,"",""),
        (1,4,8192,False,".cg",""), (1,4,8192,False,"",".cs"),
        (4,4,640,True,".cg",".cs"),
    ):
        def candidate():
            _stream_rms[(blocks,)](x,gamma,targets[2],8192,tile,read,write,serial,
                                   num_warps=warps,enable_fp_fusion=False)
            return targets[2]
        label=f"r{tile}-w{warps}-p{blocks}-serial{int(serial)}-{read}-{write}"
        result[label]=compare(label,fp16,common,candidate,ref)
    return result


def swiglu():
    from aiter import silu_and_mul

    rng=torch.Generator().manual_seed(6695)
    n=65536
    host=torch.randn((n,1536),generator=rng,dtype=FP16)
    host[0].zero_()
    x=host.to(DEVICE)
    gate,up=host.float().chunk(2,dim=-1)
    ref=(gate*torch.sigmoid(gate)*up).half()
    del gate,up,host
    out=[torch.empty((n,768),dtype=FP16,device=DEVICE) for _ in range(3)]

    def fp16():
        silu_and_mul(out[0],x)
        return out[0]

    def common():
        swiglu_rows[(n//4,)](x,out[1],out[1],n,768,4,1024,False,
                             num_warps=4,enable_fp_fusion=False)
        return out[1]

    result={}
    for tile,warps,sliced,exact,read,write in (
        (512,2,False,False,"",""),(1024,4,False,False,"",""),
        (2048,4,False,False,"",""),(4096,4,False,False,"",""),(8192,8,False,False,"",""),
        (512,2,True,False,"",""),(1024,4,True,False,"",""),
        (2048,4,True,False,"",""),(4096,4,True,False,"",""),(4096,8,True,False,"",""),
        (4096,4,True,False,".cg",""),(4096,4,True,False,"",".cs"),
        (4096,4,True,True,"",""),
    ):
        def candidate():
            _silu_rows[(triton.cdiv(n*768,tile),)](
                x,out[2],n*768,tile,sliced,exact,read,write,num_warps=warps,enable_fp_fusion=False,
            )
            return out[2]
        label=f"t{tile}-w{warps}-sliced{int(sliced)}-exact{int(exact)}-{read}-{write}"
        result[label]=compare(label,fp16,common,candidate,ref)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.device_count()==1
    result={}
    for label,fn in (("rmsnorm",rms),("swiglu_fp16",swiglu)):
        result[label]=fn()
        args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
