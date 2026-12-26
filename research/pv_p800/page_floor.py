"""Necessary exposure loss for any permutation at a given grouping granularity.

Tested on the same full 64-row physical banks as page_exposure.py. Fixed
unquantized weights, maximum-to-127 encoding, no saturation, no regrouping
of query rows. This bounds erased weight mass only, never output L2.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import torch
from redistribute import sampled_banks
from page_exposure import PAGE, TILE, LENGTH, STOP, order_by


def zero_mask(x,width):
    n,l=x.shape
    assert l%width==0
    # A shared panel is a union of indivisible width-column sets.
    groups=x.reshape(n,-1,width)
    peak=groups.amax((0,2),keepdim=True)
    # Strict comparison excludes ties. Inputs here are widened binary16,
    # and multiplying them by 254 is exact in binary32.
    return (groups*254 < peak).reshape(n,l)


def check_permutation(x,width,order):
    required=zero_mask(x,width)
    peak=x[:,order].reshape(64,-1,TILE).amax((0,2),keepdim=True)
    q=(x[:,order].reshape(64,-1,TILE)*(127./peak.clamp_min(1.e-7))).round()
    assert not (required[:,order] & (q.reshape(64,-1)!=0)).any()


def validate():
    g=torch.Generator().manual_seed(42)
    for power in (1,4,9):
        p=torch.rand(64,2*TILE,generator=g).pow(power).half().float()
        p[0]=0.
        p[1,0]=127.
        p[1,1]=.5
        p[1,2]=.499
        assert not zero_mask(p,PAGE)[1,1] and zero_mask(p,PAGE)[1,2]
        for w in (1,128,640):
            for _ in range(5):
                order=torch.randperm(2*TILE//w,generator=g)
                check_permutation(p,w,(order[:,None]*w+torch.arange(w)).flatten())
            check_permutation(p,w,order_by(p.amax(0),w))


def evaluate(state,idx,banks):
    m={str(w):dict(erased=0.,positive_erased=0,entirely_missing=0,
                   high_loss=0,oracle_erased=0.) for w in (1,PAGE,TILE)}
    rows=0
    total=0.
    nnz=0
    for p,x,keep,d,y,*_ in sampled_banks(state,idx,banks,key_priors=False):
        x=p[:,TILE:STOP]
        assert x.shape==(64,LENGTH) and torch.isfinite(x).all() and (x>=0).all()
        assert torch.equal(x.half().float(),x)
        positive=x[keep]>0
        normalized=x[keep].double()/d.double()
        total+=normalized.sum().item()
        nnz+=int(positive.sum())
        rows+=int(keep.sum())
        last=None
        for w in (1,PAGE,TILE):
            row=m[str(w)]
            required=zero_mask(x,w)[keep]
            row["erased"]+=normalized[required].sum().item()
            row["positive_erased"]+=int((positive&required).sum())
            row["entirely_missing"]+=int(((positive&~required).sum(1)==0).logical_and(positive.any(1)).sum())
            row["high_loss"]+=int(((normalized*required).sum(1)>.01).sum())
            if last is not None and w%last[0]==0:
                assert not (last[1]&~required).any()
            last=w,required
            order=order_by(x.amax(0),w)
            peak=x[:,order].reshape(64,-1,TILE).amax((0,2),keepdim=True)
            q=(x[:,order].reshape(64,-1,TILE)*(127./peak.clamp_min(1.e-7))).round()
            actual=(q.reshape(64,-1)[keep]==0)
            assert not (required[:,order]&~actual).any()
            row["oracle_erased"]+=normalized[:,order][actual].sum().item()
    return dict(rows=rows,total_mass=total,positive=nnz,widths=m)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--banks",type=int,default=12)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--layers",nargs="+",type=int,default=list(range(96,192)))
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    validate()
    out=dict(banks=args.banks,panels=24,rows={})
    assert not args.out.exists()
    for idx in args.layers:
        frame=torch.load(args.input/f"tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
        d=evaluate(frame,idx,args.banks)
        out["rows"][idx]=d
        args.out.write_text(json.dumps(out,allow_nan=False))
        print(idx,d["rows"],d["total_mass"],[item["erased"] for item in d["widths"].values()],flush=True)
