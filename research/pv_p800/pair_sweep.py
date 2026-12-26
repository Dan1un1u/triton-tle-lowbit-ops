"""Sweep K640 shared K/V pairing without changing shapes or Softmax boundaries.

Use a single prepared set of operands for all grids, and compare whole outputs
(including raw mass, peak and guard) against the 224-pair control independently
for each binary. This probe does not confer correctness or model acceptance.
"""
import argparse
import os
from pv_features import recent_layer
import json
from hashlib import sha256
from pathlib import Path
import torch
from probe_history import setup, STEM, SYMBOL, NATIVE, full, measure, SdnnKernel
from mixed_stripe_grid import _mixed_launch


def run(src,ops,counts,layer):
    state=torch.load(src,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(state[key].cuda() for key in ("q","k","v","qs","ks"))
    ctx=k.size(1)
    assert ctx in (24576,32768)
    out=torch.empty((8192,32,128),dtype=torch.bfloat16,device=q.device)
    flags=torch.empty((16,32),dtype=torch.int32,device=q.device)
    keep={}
    old=full._native_kernel
    variants={}
    def wrapper(op):
        def real(*a,**kw):
            keep.update(num=a[6],mass=a[7],peak=a[9])
            keep["n"]+=1
            op(*a,**kw)
        return real
    for name,op in ops.items():
        for c in counts:
            variants[name+str(c)]=_mixed_launch(wrapper(op),q.device,ctx,c,512)
    def deploy(*a,**kw):
        return variants[keep["key"]](*a,**kw)
    full._native_kernel=lambda sym,dev:deploy if sym==NATIVE else old(sym,dev)
    try:
        task=full.build_compact(q,k,v,qs,ks,out,flags,SYMBOL,certified_v_gain=True,
                                layer=layer,refine_peak=recent_layer(layer,ctx))
    finally:
        full._native_kernel=old
    ready,matrix,ranges,_,normalize=task.stages
    args=ready(prepare=True)
    def invoke(key):
        keep.update(key=key,n=0)
        matrix(args)
        assert keep["n"]==2,(key,keep["n"])
    checks={}
    for name in ops:
        for c in counts:
            key=name+str(c)
            invoke(key)
            for p in ("num","mass","peak"):
                keep[p].fill_(float("nan"))
            invoke(key)
            ranges(args)
            normalize(args)
            tensors={k:x.cpu() for k,x in dict(out=out,num=keep["num"],mass=keep["mass"],peak=keep["peak"],guard=flags).items()}
            assert all(x.isfinite().all() for x in tensors.values())
            if c==224:
                reference=tensors
            checks[key]={k:int(v.ne(reference[k]).sum()) for k,v in tensors.items()}
            # The paired kernel intentionally reports the max of adjacent
            # logical tasks to both positions. Verify the invariant on the
            # same union, and still record changed individual task peaks.
            peaks=tensors["peak"]
            r=reference["peak"]
            checks[key]["peak_pair_diff"]=int(peaks.reshape(-1,2).amax(1).ne(r.reshape(-1,2).amax(1)).sum())
            assert all(n==0 for k,n in checks[key].items() if k!="peak"),(key,checks[key])
    times=measure({k:lambda k=k:invoke(k) for k in variants})
    print(src.stem,{k:round(r["ms"],4) for k,r in times.items()})
    return dict(context=ctx,different=checks,graph=times)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--active",action="store_true",help="Use only the sealed binary in this run")
    p.add_argument("--arms",nargs="+",default=["clkfp","clk0","clk24"])
    p.add_argument("--counts",type=int,nargs="+",default=[224,192,200,208,212,220,228,232,236,240,244,248,252,256])
    p.add_argument("--layers",type=int,nargs="+",default=[96,143,144,191])
    p.add_argument("--root",type=Path,default=Path("/states/fast2/live-tensors"))
    p.add_argument("--out",type=Path,default=Path("pair-sweep.json"))
    a=p.parse_args()
    assert a.counts[0]==224 and all(128<=c<=256 for c in a.counts)
    setup()
    if a.active:
        full.DIRECT_NORMALIZE_MODE="direct"
        os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
        ops={"p":SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))}
    else:
        full.ADAPT_V=True
        full.FUSED_GAIN=True
        ops={n:SdnnKernel(STEM,Path("arms",n+".xpubin")) for n in a.arms}
    report={"binary":{n:sha256(op.blob).hexdigest() for n,op in ops.items()}}
    assert len(set(report["binary"].values()))==len(ops)
    for l in a.layers:
        report[l]=run(a.root/f"tail-layer-{l}.pt",ops,a.counts,l%48)
        a.out.write_text(json.dumps(report,indent=2,allow_nan=False))
