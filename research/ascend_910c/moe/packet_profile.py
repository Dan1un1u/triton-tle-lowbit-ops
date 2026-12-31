"""Count and reconstruct lossless T150 X4 messages from real local 910C Down values.

This CPU diagnostic models logical payload only. It does not measure HCCS or
assume sparse stores have one-byte granularity on 910C.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import torch


def accounting(x):
    assert x.dtype==torch.bfloat16 and x.shape==(32768,2048) and x.is_contiguous()
    n=x.numel()
    raw=x.view(torch.int16).numpy().view(np.uint16).reshape(-1,32)
    totals=dict(elements=n,logical_bytes=n*2,zeros=0,delta15=0,exception_groups=0,
                nonzero_delta15=0,nonzero_groups=0,delta7=0,exp_hist=np.zeros(256,dtype=np.int64))
    for a in np.array_split(raw,64):
        ex=((a>>7)&255).astype(np.uint8)
        offset=ex.max(1,keepdims=True)
        d=offset-ex
        escape=d>=15
        d4=np.minimum(d,15)
        # Actual 12-bit packet body, complete exponent for every escape.
        significand=((a&127)|((a>>8)&128)).astype(np.uint8)
        packed=d4[:,::2]|(d4[:,1::2]<<4)
        code=np.empty_like(d)
        code[:,::2]=packed&15
        code[:,1::2]=packed>>4
        rebuilt=offset-code
        rebuilt[code==15]=ex[escape]
        words=(rebuilt.astype(np.uint16)<<7)|(significand&127)|((significand.astype(np.uint16)&128)<<8)
        assert np.array_equal(words,a)
        zero=(a&32767)==0
        nz=escape&~zero
        totals["zeros"]+=int(zero.sum())
        totals["delta15"]+=int(escape.sum())
        totals["exception_groups"]+=int(np.any(escape,axis=1).sum())
        totals["nonzero_delta15"]+=int(nz.sum())
        totals["nonzero_groups"]+=int(np.any(nz,axis=1).sum())
        totals["delta7"]+=int((d>=7).sum())
        totals["exp_hist"]+=np.bincount(ex.flatten(),minlength=256)
    h=totals.pop("exp_hist")
    p=h[h>0].astype(float)/n
    totals.update(x4_bytes=n+n//2+n//32+totals["delta15"],
                  x4_extra_lines_bytes=n+n//2+n//32+totals["exception_groups"]*32,
                  x3_bytes=n+n*3//8+n//32+totals["delta7"],
                  exponent_bits_entropy=float(-(p*np.log2(p)).sum()),
                  exponent_min=int(np.flatnonzero(h)[0]),exponent_max=int(np.flatnonzero(h)[-1]),
                  bitwise=True)
    return totals


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("routes",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--layers",nargs="+",type=int,default=[0,2,20,47])
    a=cli.parse_args()
    torch.set_num_threads(1)
    results=[]
    for rank in range(2):
        for layer in a.layers:
            file=a.routes/f"rank{rank}/layer{layer}.pt"
            local=torch.load(file,mmap=True,map_location="cpu",weights_only=True)["partial"]
            data=accounting(local)
            results.append(dict(rank=rank,layer=layer,**data))
            print("X4",rank,layer,data["delta15"],data["x4_bytes"],flush=True)
    with a.output.open("x") as f:
        json.dump(results,f,indent=2)
