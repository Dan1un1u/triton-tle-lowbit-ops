"""Offline numeric margin check on real BF16-projection snapshots.

Do not include in speed tests. A large norm estimate is refined using actual
integer dot products. The first anchor is a lower bound on all later anchors.
"""
import argparse
import json
import math
from pathlib import Path
import torch


@torch.inference_mode()
def check(path):
    h=torch.load(path,map_location="cpu",weights_only=True)
    n=h["context"]
    low=n>8192 and h["layer"] not in [0,4,14,22,23,24,25]
    first=64 if low else 0
    q=h["q"].float()
    k=h["k"].float().view(n,4,128)
    qs=h["q_scale"].float()
    ks=h["k_scale"].float().view(n,4)
    assert tuple(q.shape)==(8192,32,128) and tuple(qs.shape)==(8192,32)
    ks*=h["softmax_scale"]*math.log2(math.e)
    v=h["v"].float().view(n,4,128)*h["v_scale"].float().view(n,4,1)
    step=v[256:8192].abs().amax(0).clamp(min=1.e-5)/254.
    coded=(v-v[256:8192].mean(0))/step if low else v
    assert torch.isfinite(coded).all() and torch.isfinite(qs).all() and torch.isfinite(ks).all()
    assert ks.min()>0 and qs.min()>0
    rows=0
    refined=0
    upper=5.
    # Each row's first history tile exists only after a full preceding group.
    history=(n-8192+torch.arange(8192)//480*480)//64*64
    valid=(history>first).nonzero().view(-1)
    stop=int(history.max())
    for head in range(32):
        j=head//8
        k0=k[first:first+64,j].contiguous()
        qq=q[valid,head].contiguous()
        a=qs[valid,head,None]
        first_scores=(qq@k0.T)*ks[first:first+64,j]
        anchor=torch.addcmul(torch.full_like(a,-5.),first_scores.amax(1,keepdim=True),a)
        kn=(torch.linalg.vector_norm(k[first:stop,j],dim=1)*ks[first:stop,j]).max()
        # Conservative FP32 rounding cushion before resolving suspicious rows.
        bound=torch.linalg.vector_norm(qq,dim=1,keepdim=True)*a*kn*1.0001-anchor+.01
        uncertain=(bound[:,0]>120).nonzero().view(-1)
        for subset in uncertain.split(128):
            if not len(subset):
                continue
            # Integer products and partial sums are exactly representable as FP32.
            scores=(qq[subset]@k[first:stop,j].T)*ks[first:stop,j]
            e=torch.addcmul(-anchor[subset],scores,a[subset])
            e.masked_fill_(torch.arange(first,stop)[None,:]>=history[valid[subset],None],-torch.inf)
            bound[subset]=e.amax(1,keepdim=True)+.01
        upper=max(upper,float(bound.max()))
        rows+=len(valid)
        refined+=len(uncertain)
    # Check both overflow of the 8-element sum before the shift and the FP16 tail.
    half=coded[(n-8192):]
    limit=max(float(coded[:64].abs().max()),float(half.abs().max()))
    region=coded[first:stop]
    return dict(layer=h["layer"],context=n,fp8=low,rows=rows,refined=refined,
                exp2_argument_bound=upper,pre_shift_safe=bool(upper<124),
                fp16_abs_peak=limit,fp16_safe=limit<65504,
                saturation_fraction=float((region.abs()>448).float().mean()) if low else None)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    a=p.parse_args()
    torch.set_num_threads(4)
    records=[]
    for fixture in sorted(Path("/fixtures").glob("prefill-kv*-layer*.pt")):
        r=check(fixture)
        records.append(r)
        print(r,flush=True)
        a.output.write_text(json.dumps(records,indent=2,allow_nan=False))
    assert len(records)==16 and all(i["pre_shift_safe"] and i["fp16_safe"] for i in records)
