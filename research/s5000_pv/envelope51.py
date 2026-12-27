"""Prefix-derived V headroom. CPU-only screening on a development trajectory.

No calibration reads past the first 8K. The unprotected V rows begin at 64,
but the original center and base scale omit positions 64..255. Add powers
of two only where the missing rows, or an affine shift, require it. Changing
the scale can change subnormals, so also report their count and error.
"""
import json
from pathlib import Path
import sys

import torch


def choose(v, zero=False):
    fit=v[256:8192]
    center=fit.mean(0)
    if zero:
        center.zero_()
    base=fit.abs().amax(0).clamp(min=1.e-5)/254
    peak=v[64:8192].abs().amax(0)+center.abs()
    def power(denom):
        return torch.exp2((peak/(base*denom)).clamp(min=1.).log2().ceil())
    return center,base,power(448.),power(224.),power(112.)


def summarize(layer):
    f=Path("/fixtures")/f"prefill-kv32768-layer{layer}.pt"
    h=torch.load(f,weights_only=True,map_location="cpu")
    v=h["v"].reshape(32768,4,128).float()*h["v_scale"].reshape(32768,4,1)
    c,base,fit,extra,two=choose(v,layer==0)
    raw=v[64:32704]
    res=raw-c
    result={}
    for name,factor in dict(unrestricted=torch.ones_like(base), r44=torch.full_like(base,16. if 22<=layer<=25 else 1.),
                            fit=fit,bit1=extra,bit2=two).items():
        scale=base*factor
        x=res/scale
        clipped=x.abs()>448
        tiny=(x.abs()<2.**-6) & (x!=0)
        y=x.clamp(-448.,448.).to(torch.float8_e4m3fn).float()*scale
        if name in ("fit","bit1","bit2"):
            assert not clipped[:8128].any()
        result[name]=dict(over=int(clipped.sum()),in_prefix=int(clipped[:8128].sum()),tiny=int(tiny.sum()),
                          peak=float(x.abs().max()),changed=int((factor>1).sum()),
                          top_multiplier=float(factor.max()),v_rel=float((y-res).norm()/raw.norm()),
                          clip_rel=float(((y-res)*clipped).norm()/raw.norm()))
    return dict(layer=layer,arms=result)


if __name__=="__main__":
    torch.set_num_threads(4)
    rows=[]
    for layer in range(48):
        if layer in (4,14,45):
            continue
        r=summarize(layer)
        rows.append(r)
        print(layer,{k:v["over"] for k,v in r["arms"].items()},flush=True)
    with Path(sys.argv[1]).open("x") as f:
        json.dump(rows,f,allow_nan=False)
