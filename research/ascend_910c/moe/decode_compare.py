"""Compare untimed terminal decode states. Use inside a private CPU container."""
from pathlib import Path
from collections import Counter
import json
import argparse

import torch


def data(root,rank):
    return torch.load(root/f"rank{rank}.pt",map_location="cpu",weights_only=True)


def compare(first,second):
    assert len(first)==len(second)==48
    totals=Counter()
    differences=Counter()
    worst={}
    counts=Counter()
    for i,(left,right) in enumerate(zip(first,second,strict=True)):
        assert left.keys()==right.keys() and len(left)==19
        for key,x in left.items():
            y=right[key]
            assert x.shape==y.shape and x.dtype==y.dtype
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            totals[key]+=x.numel()
            neq=(x.contiguous().view(torch.uint8)!=y.contiguous().view(torch.uint8))
            differences[key]+=int(neq.reshape(-1,x.element_size()).any(-1).sum())
            if neq.any():
                counts[key]+=1
                e=float((x.double()-y.double()).norm()/x.double().norm().clamp(min=1.e-30))
                if e>worst.get(key,{}).get("l2",-1.):
                    worst[key]={"l2":e, "layer":i}
    return dict(layers=len(first),total=totals,different=differences,
                affected_layers=counts,worst=worst,bitwise=not any(differences.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("baseline",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--lossy",action="store_true")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    rows=[compare(data(args.baseline,i),data(args.candidate,i)) for i in (0,1)]
    if args.output:
        with args.output.open("x") as out:
            json.dump(rows,out,indent=2)
    else:
        print(json.dumps(rows,indent=2),flush=True)
    if not args.lossy:
        assert all(r["bitwise"] for r in rows)
