"""M180. CPU-only screen, no tuning on user requests or qualification data.

Use actual recorded BF16 outputs (not fresh logits from the holdout set)
to ask how much scale information a return packet needs. The E4M5 proxy
divides already rounded BF16 by s. Direct INT32 projection times per-column
weight scale must be evaluated independently on device before interpreting
any accuracy or speed result.
"""
from pathlib import Path
import argparse
import json
import torch
from ffn_return import distance,merge


def quantile(x):
    return torch.quantile(x.flatten().float(),torch.tensor([.1,.5,.9,.99,1.])).tolist()


def clip(slab,gain,k):
    s=gain.clamp_min(1.e-24)
    codes=(slab/s*(127./k)).round()
    return codes.clamp(-127,127)*s*(k/127.)


def scaled(x,top,nbits):
    # Scale-free approximation on the normalized output. Include gradual
    # underflow in the CPU screen and count all clipped values.
    hi=(1<<(4+nbits))-1
    drop=23-nbits
    bias=(top+127-15)<<23
    raw=x.abs().view(torch.int32)
    assert bool(torch.isfinite(x).all())
    code=(raw-bias+(1<<(drop-1)))>>drop
    low=code<(1<<nbits)
    small=2.**(top-14-nbits)
    u=torch.where(low,(x.abs()*(1./small)).round().int(),code)
    v=torch.where(low,u*small,((u.clamp_max(hi)<<drop)+bias).view(torch.float32))
    return torch.copysign(v,x),int((u>hi).sum()),int(low.sum())


def screen(d):
    assert d["down"].shape==(65536,2048)
    assert torch.equal(merge(d["down"],d["inverse"],d["weights"],d["factor"]),d["out"])
    exp=torch.arange(128).repeat_interleave(d["counts"].long())
    rms_w=torch.stack([((w.float()*s.reshape(-1,1)).square().sum(1)).sqrt()
                       for w,s in zip(d["dw"],d["dws"])])
    gain=rms_w.square().mean(1).sqrt()
    s=d["scale"].float().flatten()
    assert bool((s>=0).all()) and bool(torch.isfinite(s).all())
    a=d["mid"].float().square().mean(-1).sqrt()*s
    est=gain[exp]*a
    slab=d["down"][::8].float()
    rms=slab.square().mean(1).sqrt()
    r=dict(site=d["call"],rows=65536,sample_stride=8,
           rms_ratio=quantile(rms/est[::8].clamp_min(1e-20)),
           peak_ratio=quantile(slab.abs().amax(1)/est[::8].clamp_min(1e-20)),
           sampled={},screen={})
    for name,sc in [("predicted",est[::8,None]),("true_rms",rms[:,None]),
                    ("channel",a[::8,None]*rms_w[exp[::8]])]:
        r["sampled"][name]={k:distance(clip(slab,sc,k),slab)["l2"] for k in (4,8,16)}
    for top,bits in ((10,5),(14,5),(10,6)):
        vals=[]
        over=under=0
        for i in range(0,65536,4096):
            step=s[i:i+4096,None]
            old=d["down"][i:i+4096].float()
            norm=old/torch.where(step>0,step,1.)
            u,hi,low=scaled(norm,top,bits)
            over+=hi
            under+=low
            vals.append(u*step)
        values=torch.cat(vals)
        out=merge(values,d["inverse"],d["weights"],d["factor"])
        r["screen"][str((top,bits))]=dict(down=distance(values,d["down"]),
                                        routed=distance(out,d["out"]),
                                        saturated=over,subnormal=under)
        del values,out,vals
    return r


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    for f in sorted(args.root.glob("block*.pt")):
        print(json.dumps(screen(torch.load(f,weights_only=True,mmap=True,map_location="cpu")),
                         allow_nan=False),flush=True)
