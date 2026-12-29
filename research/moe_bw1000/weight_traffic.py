"""Read-only CPU diagnosis of lossless weight traffic on the private captured layers."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import numpy as np
import torch


def payload(w):
    w=w.detach().numpy()
    assert w.dtype==np.int8 and w.flags.c_contiguous
    stats=np.zeros(256,np.int64)
    groups={n:dict(zero=0,six=0,seven=0) for n in (16,64,256,1024)}
    for a in w:
        stats+=np.bincount(a.view(np.uint8).reshape(-1),minlength=256)
        high=a.view(np.uint8)
        # Fold the sign bit so abs(-128) is never computed in int8.
        key=np.bitwise_xor(high,np.where(high>=128,np.uint8(255),np.uint8(0)))
        for n,row in groups.items():
            m=key.reshape(-1,n).max(1)
            row["zero"]+=int((a.reshape(-1,n)==0).all(1).sum())
            row["six"]+=int((m<32).sum())
            row["seven"]+=int((m<64).sum())
    total=int(stats.sum())
    assert total==w.size
    p=stats/total
    h=float(-(p[p>0]*np.log2(p[p>0])).sum())
    codes=np.arange(256,dtype=np.uint8).view(np.int8)
    for n,row in groups.items():
        all_groups=total//n
        zero,six,seven=[row[t]/all_groups for t in ("zero","six","seven")]
        row.update(count=all_groups,zero_fraction=zero,sixbit_fraction=six,sevenbit_fraction=seven,
                   ideal_bits_with_2bit_header=8-seven-six-6*zero+2/n)
    return dict(bytes=total,empirical_entropy_bit=h,
                zero=float(p[0]),outside_signed6=float(p[(codes< -32)|(codes>=32)].sum()),
                outside_signed7=float(p[(codes< -64)|(codes>=64)].sum()),groups=groups)


def hot(seq):
    ids=[set(int(u) for u in t.flatten().tolist()) for t in seq]
    assert len(ids)==127 and all(len(i)==8 for i in ids)
    votes=Counter(k for s in ids for k in s)
    return dict(consecutive_overlap=sum(len(j&k) for j,k in zip(ids,ids[1:]))/(126*8),
        reference_mass={k:sum(n for _,n in votes.most_common(k))/(127*8) for k in (1,4,8,16,32,64)},
        experts=len(votes))


def record(root):
    batch=torch.load(root/"decode.pt",map_location="cpu",weights_only=True)
    source=hashlib.sha256((root/"index.json").read_bytes()).hexdigest()
    report=dict(index=source,note="Sampling only, no weight coding chosen. Header excludes offsets, alignment, decode work.",
                sites={})
    files=sorted(root.glob("block*-layer*.pt"))
    assert len(files)==4
    for f in files:
        x=torch.load(f,map_location="cpu",weights_only=True,mmap=True)
        layer=x["call"]%48
        report["sites"][layer]=dict(topk=hot(batch[layer]["ids"]),gate=payload(x["w"]),down=payload(x["dw"]))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    with a.dest.open("x") as f: json.dump(record(a.src),f,indent=1,allow_nan=False)
