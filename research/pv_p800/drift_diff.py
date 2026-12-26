"""Report relative L2, gain and cosine between paired private layer probes."""
from pathlib import Path
import argparse
import json
import torch


def metrics(a,b):
    left=a.float().flatten()
    right=b.float().flatten()
    assert left.numel()==right.numel()
    if not (left.isfinite().all() and right.isfinite().all()):
        return dict(nonfinite=True)
    denom=float(left.norm().clamp_min(1.e-24))
    return dict(l2=float((left-right).norm())/denom,gain=float(right.norm())/denom,
                cosine=float(torch.cosine_similarity(left,right,dim=0)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("a",type=Path)
    p.add_argument("b",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    a,b=(torch.load(x,weights_only=True,map_location="cpu") for x in (args.a,args.b))
    print("PROBES",len(a),len(b),len(a.keys()&b.keys()))
    info={}
    for key in sorted(a.keys() & b.keys()):
        x,y=a[key],b[key]
        if len(x)!=4 or len(y)!=4:
            print("SKIP repeated",key,len(x),len(y))
            continue
        if x[0].numel()!=y[0].numel():
            print("SKIP shapes",key,x[0].shape,y[0].shape)
            continue
        info[key]={"chunks":[metrics(xx,yy) for xx,yy in zip(x,y)],
                   "first":metrics(x[0][0],y[0][0]), "last":metrics(x[3][-1],y[3][-1]),
                   "all":metrics(torch.stack(x),torch.stack(y))}
    assert len(info)>48
    args.out.write_text(json.dumps(info,allow_nan=False))
    def value(key):
        if key not in info: return "-"
        return "%.4g"%info[key]["all"].get("l2",float("nan"))
    tags=["pre/0","qkv/0","qn/0","kn/0","context/0","out/0","attn/0","post/0","post/1","router/0","moe/0","block/1"]
    print("layer"," ".join(tags))
    for n in (0,1,2,3,4,8,12,16,24,32,40,47):
        print(n,*[value(f"{n}/{k}") for k in tags])


if __name__=="__main__":
    main()
