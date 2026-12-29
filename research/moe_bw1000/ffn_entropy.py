"""M44. Distribution screening, never read text prompts or create an alternative checkpoint."""
import argparse
import json
from pathlib import Path
import torch


def run(paths):
    report=[]
    for path in paths:
        d=torch.load(path,weights_only=True,map_location="cpu")
        for key in ("w","dw"):
            # One out of every 8 physical 1024-byte panels for each expert.
            x=d[key].view(128,-1,1024)[:,::8].contiguous().view(-1)
            assert x.dtype==torch.int8
            h=x.int().add_(128).bincount(minlength=256)/x.numel()
            info=dict(site=d["call"],matrix=key,count=x.numel(),
                 entropy=float(-(h*torch.log2(h+1.e-20)).sum()),
                 rms=float(x.float().square().mean().sqrt()))
            for bits in (6,7):
                p=2**(bits-1)
                flag=((x< -p)|(x>=p)).view(-1,1024)
                info[bits]=dict(outside=float(flag.float().mean()),fit={
                    n:float((~flag.view(-1,n).any(1)).float().mean()) for n in (8,32,64,128,512)})
            report.append(info)
            print(info["site"],key,info["entropy"],flush=True)
        del d
    assert len(report)==8
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    data=run(sorted(a.folder.glob("block*-layer*.pt")))
    a.out.write_text(json.dumps(data,allow_nan=False)+"\n")
