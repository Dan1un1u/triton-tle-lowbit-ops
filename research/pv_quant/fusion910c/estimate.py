"""Untimed PyTorch screening on held-back C8 activations, without task labels.

The page partial uses a single rounding to FP16. The optional mean correction
is optimistic (no second V requantization or layout costs). This estimator
does not represent hardware fallback, so it cannot pass a kernel for use.
"""
import argparse
import json
from pathlib import Path
import os
import torch
import multiprocessing as mp


def init(t, n):
    cores = sorted(os.sched_getaffinity(0))
    start = (mp.current_process()._identity[-1]-1)%n*(len(cores)//n)
    os.sched_setaffinity(0, cores[start:start+t])
    torch.set_num_threads(t)
    torch.set_num_interop_threads(1)


def load(f):
    return torch.load(f, map_location='cpu', weights_only=True)


def l2(a, b):
    return float((a-b).norm()/b.norm().clamp_min(1e-30))


@torch.inference_mode()
def case(job):
    root, r, i, ctx, count = job
    path = root / f"pv-r{r}"
    x = load(path / f"rows-{i}-{ctx}.pt")
    kv = load(path / f"cache-{i}.pt")
    out = {}
    idx = torch.arange(count)*8191//(count-1)
    step = 64 if ctx == 16384 else 1024
    b = ctx//512
    j = torch.arange(b)[None,:]
    last = ((idx+ctx-8192)//512)[:,None]
    edge = ((j == 0)|(j >= last))[...,None]
    col=torch.arange(512)
    groups = (col%128)//16+j.T*5
    theta = ((5*col+2*(groups%8)+(groups//8)%2)%16/16 - 128).half()
    valid = torch.arange(ctx)[None,:] <= idx[:,None]+ctx-8192
    for g in range(2):
        def flatten(name):
            return kv[name][:b,g].permute(0,2,1,3).contiguous().view(ctx,128).float()
        k = flatten("k")
        v = flatten("v").view(b,512,128)
        sv = kv["sv"][g].float()
        center = v[:16 if b==32 else 32].mean((0,1))
        for head in range(g*8,g*8+8):
            val = (x["qc"][idx,head].float() @ k.T)/step
            if step==1024:
                val = val.round().clamp(-128,127)
            s = (x["qs"][idx,head,None] * (step/(128**.5))).half()
            z = (val.half().float()*s.float()).masked_fill(~valid,-torch.inf).view(count,b,512)
            peak = z.half().amax(2,True).clamp_min(-80.)
            multiplier = peak.float().exp()
            part = {}
            for shift in (5.53125,4.84375):
                off = peak-shift
                expo = torch.where(edge,z.half()-off,(z-off.float()).half()).float().exp().half()
                den = (expo.float().sum(-1,True) * multiplier).sum(1)
                def make(name, codes, center_v=None):
                    raw = torch.where(edge,expo,codes).float()
                    subtotal = torch.bmm(raw.transpose(0,1).contiguous(),v).transpose(0,1)
                    if center_v is not None:
                        deviation = (expo.float()-raw).sum(-1,True)
                        subtotal = subtotal+deviation*center_v
                    part[name] = ((subtotal/512).half().float()*multiplier)
                    result = (part[name].sum(1)*sv*512/den).bfloat16().float()
                    out.setdefault(name,[]).append(result)
                if shift > 5:
                    make("float",expo)
                    make("orbit",(expo+theta).floor().clamp(-128,127)+128.)
                    make("scalar",(expo-127.5).floor().clamp(-128,127)+128.)
                    off2 = torch.where((j%2).bool(),-127.4375,-127.5).half()[...,None]
                    make("two",(expo+off2).floor().clamp(-128,127)+128.)
                else:
                    coded=expo.round().clamp(0,127)
                    make("r7",coded)
                    make("r7_center",coded,center)
                    make("r7_local",coded,v.mean(1))
    ref = x["bf"][idx].float()
    return dict(rank=r, layer=i, ctx=ctx, rows=count,
                l2={k:l2(torch.stack(v,1),ref) for k,v in out.items()})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("data",type=Path)
    ap.add_argument("--workers",type=int,default=10)
    ap.add_argument("--threads",type=int,default=3)
    ap.add_argument("--rows",type=int,default=96)
    ap.add_argument("--ctx",nargs="+",type=int,default=[32768])
    ap.add_argument("--out",type=Path)
    a=ap.parse_args()
    d=json.loads((a.data/"c8-result.json").read_bytes())
    assert d["kv_install"]==d["kv_after"]
    jobs=[(a.data,r,i,c,a.rows) for c in a.ctx for i in range(48) for r in (0,1)]
    a.out.mkdir(parents=True,exist_ok=True)
    with mp.get_context("spawn").Pool(a.workers, initializer=init, initargs=(a.threads,a.workers)) as pool:
        for z in pool.imap_unordered(case,jobs):
            name="{ctx}-{layer}-{rank}".format(**z)
            (a.out/(name+".json")).write_text(json.dumps(z,allow_nan=False))
            print(name, *(round(100*n,3) for n in z["l2"].values()),flush=True)


if __name__=="__main__":
    main()
