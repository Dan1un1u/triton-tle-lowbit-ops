"""RMSNorm cost model with exact per-row output auditing, outside production."""
import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from bench_five import paired
from o_replay import fingerprint
from portable.rmsnorm import _rmsnorm, rmsnorm_bf16


@triton.jit
def _norm_peak(X, R, Gamma, Y, Updated, Code, Scale, EPS: tl.constexpr,
               BITS: tl.constexpr, EARLY: tl.constexpr, RELAX: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 2048)
    i = row * 2048 + j
    y = tl.load(X+i).to(tl.float32) + tl.load(R+i).to(tl.float32)
    if EARLY:
        g = tl.load(Gamma+j)
    tl.store(Updated+i, y.to(tl.bfloat16))
    inv = tl.rsqrt(tl.sum(y*y, 0) * (1. / 2048) + EPS)
    u = (y * inv).to(tl.bfloat16)
    if not EARLY:
        g = tl.load(Gamma+j)
    v = (u.to(tl.float32) * g.to(tl.float32)).to(tl.bfloat16)
    tl.store(Y+i, v)
    f = v.to(tl.float32)
    if BITS:
        a = tl.max((v.to(tl.uint16, bitcast=True) & 32767).to(tl.int32), 0)
        peak = (a << 16).to(tl.float32, bitcast=True)
    else:
        peak = tl.max(tl.abs(f), 0)
    scale = peak * (1. / 127.)
    ratio = f * (127. / tl.where(peak > 0., peak, 1.))
    if not RELAX:
        ratio = tl.maximum(-127., tl.minimum(127., ratio))
    # Diagnostic RELAX requires finite ratios. Production keeps the clamp.
    c = ((ratio + 12582912.).to(tl.int32, bitcast=True)-0x4b400000).to(tl.int8)
    tl.store(Code+i, c)
    tl.store(Scale+row, scale)


def samples(rows):
    x = torch.randn((rows,2048), device="cuda").bfloat16()
    r = (torch.randn_like(x.float())*4).bfloat16()
    g = torch.randn_like(x[0].float()).bfloat16()
    if rows >= 32:
        x[1:9] = -r[1:9]
        r[9:17] = 0
        x[9:17] = 0
        x[9:17,0] = 1.
        x[17] = torch.linspace(-127, 127, 2048, device="cuda").bfloat16()
        r[17] = x[17]
    return x,r,g


def trial(rows, steps, rounds):
    data = [samples(rows) for _ in range(steps)]
    methods = {"base":(4,False,False,False), "bits":(4,True,False,False),
               "early":(4,False,True,False), "both":(4,True,True,False),
               "cheap":(4,True,True,True), "bits2":(2,True,True,False),
               "bits1":(1,True,True,False), "bits8":(8,True,True,False)}
    info = {}
    def one(x,r,g,name,report=False):
        n,b,e,d = methods[name]
        if name=="base":
            v,u,(c,s)=rmsnorm_bf16(x,g,1.e-6,residual=r,quantize=True)
            if report:
                h=_rmsnorm[(rows,)](x,r,g,c,s,u,v,2048,1.e-6,True,True,True,False,
                                    num_warps=n,enable_fp_fusion=False)
        else:
            v,u=torch.empty_like(x),torch.empty_like(x)
            c=torch.empty_like(x,dtype=torch.int8)
            s=torch.empty(rows,dtype=torch.float32,device=x.device)
            h=_norm_peak[(rows,)](x,r,g,v,u,c,s,1.e-6,b,e,d,num_warps=n,enable_fp_fusion=False)
        if report:
            info[name]=fingerprint(h)
        return v,u,c,s
    def run(name):
        return tuple(x for xyz in data for x in one(*xyz,name))
    for name in methods:
        one(*data[0],name,True)
    times, out=paired({n:lambda n=n:run(n) for n in methods}, rounds=rounds,
                      burst=8 if rows==1 else 2)
    stats={}
    for name,values in out.items():
        delta=[sum(int(torch.count_nonzero(v!=ref).item()) for v,ref in zip(
            values[i::4],out["base"][i::4],strict=True)) for i in range(4)]
        stats[name]=dict(changed=delta, us=times["median_us"][name]/steps)
    for key in ("bits","early","both"):
        assert stats[key]["changed"] == [0,0,0,0], (key,stats[key])
    print(rows,stats,flush=True)
    return dict(rows=rows, steps=steps, stats=stats, timing=times, isa=info)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--rounds",type=int,default=44)
    args=parser.parse_args()
    torch.manual_seed(252)
    result=dict(simulated=True, exercises=["normalized","residual","codes","scale"],
                tests=[trial(1,32,args.rounds),trial(8192,1,args.rounds)], complete=True)
    Path("norm-probe.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
