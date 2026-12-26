"""Inspect the actual P800 row guards without reading user text or tokenizer output.

Measure peak against sampled anchor using exact emulation of INT8 products.
Sample damaged and ordinary banks separately. An overflow risk denotes the
floating score excursion, not the actual number of device guard firings.
"""
import argparse
import json
from pathlib import Path
import math
from collections import Counter

import torch


def quantiles(x):
    if not x.numel(): return None
    return [round(float(e),5) for e in torch.quantile(x.float(),torch.tensor([0.,.05,.5,.95,.99,1.]))]


def panel_stats(frame,limit):
    flags=torch.zeros((32,64),dtype=torch.bool)
    for window,tiles in frame["repair_plan"]:
        for head,tile in tiles:
            flags[head,window//128+tile]=True
    q,k,qs,ks=(frame[n] for n in ("q","k","qs","ks"))
    width=k.shape[1]
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    reindex=layout[torch.argsort(frame["inverse"].flatten().long())].view(-1,64)
    anchors=frame["center"].view(-1,64)
    assert anchors.shape==reindex.shape
    selected=flags[reindex//8192,(reindex%8192)//128]
    stats=dict(tiles=int(flags.sum()), active_heads=int(flags.any(1).sum()), kv_heads=flags.view(4,-1).sum(1).tolist(),
               ctx=width)
    columns=torch.arange(width)[None,:]
    for mode,bit in [("risk",True),("ordinary",False)]:
        regions=(selected.any(1)==bit).nonzero().flatten()
        if not regions.numel(): continue
        samples=regions[torch.linspace(0,regions.numel()-1,min(regions.numel(),limit)).round().long()]
        series=[]
        token=Counter()
        for j in samples:
            ids=reindex[j]
            h=int(ids[0]//65536)
            pos=ids%8192+width-8192
            tile=512 if width>=24576 else 384
            causal=columns>=int(pos.min())//tile*tile
            raw=q.reshape(-1,128)[ids].float()@k[h].float().T
            raw=(raw/160000.).half().mul_((qs.reshape(-1,1)[ids]*160000.).half()).mul_(ks[h].half()).float()
            raw.masked_fill_(columns>pos[:,None],-torch.inf)
            scale=math.log(float(frame["factors"][h]))
            z=raw-anchors[j,:,None]
            mass=torch.logsumexp(z,1)
            z=z.float()-causal.float()*scale
            peak=z.amax(1)
            arg=z.argmax(1)
            valid=selected[j]==bit
            base=torch.tensor([float(anchors[j,0])]).expand(64)
            if valid.any():
                series.append(torch.stack([base,mass,peak,(arg==0).float(),
                              (arg<64).float(),(arg<256).float(),(arg>=pos-8).float()],1)[valid])
                for shift in ((pos-arg)[valid & (peak>=11)]).tolist():
                    token[int(shift)]+=1
        if not series: continue
        data=torch.cat(series)
        base,mass,peak=data[:,:3].unbind(1)
        low=math.log(.05/2**(8 if width==8192 else 4))
        stats[mode]=dict(banks=len(samples),rows=data.size(0),base=quantiles(base),
                  log_mass=quantiles(mass),peak=quantiles(peak),
                  low=int((mass<low).sum()),high=int((peak>math.log(64000.)).sum()),
                  first_sample=data[:,3:].mean(0).tolist(),high_hot_offsets=token.most_common(8),
                  risks_by_shift={d:int(((mass<low+d)|(peak>math.log(64000.)+d)).sum())
                                  for d in range(-4,13,2)})
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dir",type=Path,default=Path("live-tensors"))
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--output",type=Path,default=Path("guard-map.json"))
    args=p.parse_args()
    torch.set_num_threads(4)
    result={}
    for file in sorted(args.dir.glob("tail-layer-*.pt"),key=lambda f:int(f.stem.split("-")[-1])):
        i=int(file.stem.split("-")[-1])
        state=torch.load(file,map_location="cpu",weights_only=True)
        x=panel_stats(state,args.count)
        result[i]=x
        print("GUARD",i,x["tiles"],x["active_heads"],x.get("risk",{}).get("risks_by_shift"),flush=True)
        args.output.write_text(json.dumps(result,allow_nan=False))
    assert result
