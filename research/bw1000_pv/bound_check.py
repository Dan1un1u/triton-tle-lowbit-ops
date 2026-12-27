"""Measure strict Cauchy bounds without exporting actual projections."""
import json
import math
from pathlib import Path

import torch

from live_reference import unpack, digest


def norm(code, scale):
    return torch.sqrt(torch.sum(code.float().square(), dim=-1))*scale


@torch.no_grad()
def main():
    root=Path("/cases")
    snapshot=root/"live.json"
    run=json.loads(snapshot.read_bytes())
    assert run["diagnostic"] and run["keys"]==[8192,16384,24576,32768]
    scale=math.log2(math.e)/math.sqrt(128)
    results=[]
    risks={}
    for layer in run["layers"]:
        ktop=torch.zeros(4,device="cuda")
        peak_ks=ktop.clone()
        for n in run["keys"]:
            z=torch.load(root/f"live-{layer}-{n}.pt",weights_only=True,map_location="cpu")
            q=norm(z["query"].cuda(),z["scale"].cuda()).view(-1,4,8)
            qs=z["scale"].cuda().view(-1,4,8)
            ks=z["ks"].cuda()
            ks=((ks.view(torch.int32)+2)&-4).view(torch.float32)
            k=norm(unpack(z["k"].cuda(),True),ks)
            # Only middle INT8 groups. Exclude the first and most recent 256 keys.
            if n>8192:
                ktop=torch.maximum(ktop,last_top)
                peak_ks=torch.maximum(peak_ks,last_peak)
            first=256 if n==8192 else 0
            last_top=k[first:].amax(0)
            last_peak=ks[first:].amax(0)
            edge=torch.maximum(ktop,k[first:-256].amax(0))
            pks=torch.maximum(peak_ks,ks[first:-256].amax(0))
            worst=q*edge[None,:,None]*scale
            simple=qs*pks[None,:,None]*(128*128*128*scale)
            note=dict(layer=layer,keys=n,q_max=float(q.amax()),k_max=float(edge.amax()),
                      per_head_q=q.amax((0,2)).tolist(),per_head_k=edge.tolist(),
                      bound=float(worst.amax()),limit236=int((worst>236).any(-1).sum()),
                      simple236=int((simple>236).any(-1).sum()),simple=float(simple.amax()))
            for limit in range(16,85,4):
                active=(q*limit*scale>236).any(-1)|(edge>limit)
                freq=risks.setdefault(limit,[0,0,0])
                freq[0]+=int(active.sum())
                freq[1]+=int((edge>limit).sum())
                freq[2]+=int((q*limit*scale>236).any(-1).sum())
            results.append(note)
        print(layer,*[round(max(t[k] for t in results[-4:]),3) for k in ["q_max","k_max","bound","simple"]], flush=True)
    out=dict(snapshot=digest(snapshot),complete=True,tokens=len(results)*8192*4,risks=risks,rows=results)
    Path("bound.json").write_text(json.dumps(out,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
