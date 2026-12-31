"""All rows of the diagnostic D path, exact integer dots before scaling."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import torch


def totals(x):
    return float(x.float().square().sum(dtype=torch.float64))


def one(frame):
    q,k,v,sq,sk=[frame[n] for n in ("q","k","v","qs","ks")]
    d,e=frame["stable"],frame["current"]
    ctx=int(frame["ctx"])
    assert q.dtype==k.dtype==torch.int8 and bfloat(v,d,e)
    assert d.shape==e.shape==(8192,32,128)
    assert all(t.isfinite().all() for t in (d,e,v,sq,sk))
    assert q.shape==(32,8192,128) and k.shape==v.shape==(4,ctx,128)
    assert sq.dtype==sk.dtype==torch.float32
    stats=[]
    for head in range(32):
        h=head//8
        num,den,current,device,energy=0.,0.,0.,0.,0.
        vv=v[h].half().float().view(-1,256,128)
        kv=k[h].T
        cols=torch.arange(ctx)[None,:]
        for first in range(0,8192,256):
            rows=slice(first,first+256)
            end=ctx-8192+first+256
            # 128 products of signed bytes fit exactly in both INT32 and FP32.
            raw=torch._int_mm(q[head,rows].contiguous(),kv[:,:end])
            assert raw.dtype==torch.int32
            score=raw.float()*sq[head,rows,None]*sk[h,None,:end]
            visible=cols[:,:end]<=ctx-8192+torch.arange(first,first+256)[:,None]
            shaped=score.masked_fill(~visible,-1.e20).view(256,-1,256)
            peak=shaped.amax(-1)
            p=(shaped-peak[...,None]).exp().masked_fill_(~visible.view_as(shaped),0.)
            weights=(peak-peak.amax(1,keepdim=True)).exp()
            mass=(p.sum(2)*weights).sum(1,keepdim=True)
            assert (mass>0).all() and mass.isfinite().all()
            parts=torch.einsum("rsk,skd->rsd",p.half().float(),vv[:end//256])
            original=(parts*(weights/mass)[...,None]).sum(1).bfloat16().float()
            measured=d[rows,head].float()
            prod=e[rows,head].float()
            num+=totals(measured-original)
            den+=totals(original)
            current+=totals(prod-original)
            device+=totals(prod-measured)
            energy+=totals(measured)
        stats.append([num,den,current,device,energy])
        if head%8==7:
            print("STABLE_ORACLE",ctx,frame["layer"],head+1,flush=True)
    a,b,c,f,g=map(sum,zip(*stats))
    l2=math.sqrt(a/b)
    assert l2<.01
    return dict(ctx=ctx,layer=frame["layer"],elements=d.numel(),finite=True,repaired_E=frame["repairs"],
                implementation_D=l2,head_max=max(math.sqrt(x/y) for x,y,*_ in stats),
                E_vs_oracle_D=math.sqrt(c/b),E_vs_device_D=math.sqrt(f/g))


def bfloat(*args):
    return all(t.dtype==torch.bfloat16 for t in args)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("private",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    kernel=hashlib.sha256((args.private/"stable_full.py").read_bytes()).hexdigest()
    assert kernel=="b53cfe838baa5ba7b332a1edf28e4f5a9a4f9b3a5f9e3be561c81dc08fe639c2"
    rows=[]
    for ctx,layer in ((8192,0),(16384,0),(24576,0),(32768,0),(32768,47)):
        item=torch.load(args.private/f"stable-{ctx}-{layer}.pt",weights_only=True,map_location="cpu")
        assert (item["ctx"],item["layer"])==(ctx,layer)
        rows.append(one(item))
    with args.out.open("x") as f:
        json.dump(dict(kernel=kernel,checks=rows),f,allow_nan=False,indent=2)
        f.write("\n")
