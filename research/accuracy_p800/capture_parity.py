"""Verify identical raw tensors prior to the intervention at the MoE input."""
import argparse
from pathlib import Path
import torch

from trajectory import open_trace, read, save


def audit(reset, cascade):
    paths=(reset,cascade)
    info=[read(p/"results/study.json") for p in paths]
    assert all(m["completed"] and m["teacher_forced"] for m in info)
    assert info[0]["arm"]==info[1]["arm"] and info[0]["arm"] in ("E","F")
    assert info[0]["device_uuid"]==info[1]["device_uuid"]
    counts={k:0 for k in ("context","output_proj")}
    n=0
    for m,b in zip(*(x["observations"] for x in info),strict=True):
        assert not m["cascade"] and b["cascade"] and m["matched"] and b["matched"]
        assert all(m[k]==b[k] for k in ("request","teacher_digest","case","layers","page"))
        for layer in m["layers"]:
            for chunk in range(1,5):
                x,y=(open_trace(d/"trace-private"/str(m["case"])/f"out-{layer:02d}-{chunk}.pt")
                     for d in paths)
                for k in counts:
                    assert x[k].dtype==y[k].dtype and torch.equal(x[k],y[k]), (m["case"],layer,chunk,k)
                    counts[k]+=x[k].numel()
                n+=1
    assert n==80
    return dict(arm=info[0]["arm"],pairs=n,equal_values=counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("runs",nargs=4,type=Path,metavar="RUN",help="E reset, E cascade, F reset, F cascade")
    args=p.parse_args()
    result={tag:audit(*args.runs[i:i+2]) for tag,i in (("E",0),("F",2))}
    assert all(k==r["arm"] for k,r in result.items())
    print(result)
    save(args.out,result)
