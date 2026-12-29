"""M76. Test whether co-routed experts can merge *before* BF16 materialization.

No upstream reference, hidden state, routing vector or answer is exported.
Use only integer counts, and never assume an association change is free.
"""
import argparse
from pathlib import Path
import json


def recover(d):
    import torch
    count=d["counts"].long().view(-1)
    order=d["order"].long().flatten()
    inv=d["inverse"].long().flatten()
    assert count.shape==(128,) and int(count.sum())==65536
    assert torch.equal(order[inv],torch.arange(65536))
    key=torch.arange(128).repeat_interleave(count)[inv].reshape(8192,8)
    f=key.sort(1).values
    assert (f[:,1:]>f[:,:-1]).all()
    return key


def overlap(key):
    import torch
    # S296 consumes the eight scores in two sequential parity chains,
    # accumulating FP32. Only the first two terms commute freely.
    hist=torch.bincount(key.flatten(),minlength=128)
    stats=dict(tokens=len(key),experts=int((hist>0).sum()),top=int(hist.max()),
               top8_share=int(hist.topk(8).values.sum())/key.numel(),groups={})
    for count in (2,3,4):
        for commute in (False,True):
            keys=[]
            for p in (0,1):
                x=key[:,p::2][:,:count].clone()
                if commute: x[:,:2]=x[:,:2].sort(1).values
                t=x[:,0]
                for i in range(1,count): t=t*128+x[:,i]
                keys.append(t)
            # Pool even/odd groups. Prefix weights still come from the route rows.
            u=torch.cat(keys).unique(return_counts=True)[1]
            # A partial must be FP32 to retain the order-accurate weighted sum.
            # The best case below counts only full aligned contractions.
            n={"prefix":count,"commute_first":commute,"distinct":len(u),"max":int(u.max())}
            for m in (32,64,128):
                rows=int((u//m*m).sum())
                excess=int((((u+m-1)//m)*m-u).sum())*count
                n[str(m)]=dict(rows=rows,extra_padded_if_all=excess,
                               avoid_bytes=rows*(count*2-4)*2048*2,
                               fraction=rows*(count-2)/key.numel())
            stats["groups"][f"p{count}_{int(commute)}"]=n
    return stats


def collect(cases):
    import torch
    data=[]
    for path in sorted(cases.glob("block*-layer*.pt")):
        d=torch.load(path,weights_only=True,map_location="cpu")
        v=overlap(recover(d))
        v["site"]=int(d["call"])
        data.append(v)
        del d
    assert [x["site"] for x in data]==[0,60,120,191]
    return dict(meaning="Whole tiles only. Optimistic shared parity-prefix grouping, FP32 partial.",sites=data)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    with a.dest.open("x") as fp: json.dump(collect(a.inputs),fp,allow_nan=False)
