"""Reconstruct frozen, R37, R44 and scale changes from exactly one KV snapshot."""
from pathlib import Path
import hashlib
import json
import argparse
import math
import os

import torch

from graph import native, time_graphs, capture_graph, read
from probe31 import verified, describe


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def run(a,ctx):
    data=read(ctx,a.layer)
    q,k,v,table,seq,offsets,ctx,scale=data
    ids=table[0,:ctx//64].long().cpu()
    assert len(ids.unique())==len(ids)
    def gathered(x):
        return x.cpu().index_select(0,ids).flatten(0,1)
    vv=gathered(v.codes).float()*gathered(v.scales).float()[...,None]
    stop=(ctx-8192+(8191//480)*480)//64*64
    proof=dict(q=sha(q.codes),qs=sha(q.scales),k=sha(gathered(k.codes)),
               ks=sha(gathered(k.scales)),v=sha(gathered(v.codes)),vs=sha(gathered(v.scales)))
    shape=lambda:torch.empty_like(q.codes,dtype=torch.bfloat16)
    base=shape()
    def original():
        assert native.prefill_paged_attention(q,k,v,table,seq,offsets,base,ctx,scale)
    original()
    ref=base.cpu().float()
    assert torch.isfinite(ref).all()
    original_norm2=ref.square().sum().item()
    contents={}
    stage=verified(data,a.current)
    stage.calibrate()
    def inspect(tag,output):
        z=output.cpu().float()
        assert torch.isfinite(z).all()
        d=(z-ref).square().sum(2)
        loc=int(d.argmax())
        return dict(output_sha256=sha(output),l2=math.sqrt(d.sum().item()/original_norm2),
                    d2_byhead=d.sum(0).tolist(),worst=[loc//32,loc%32,float(d.max())])
    def execute(label,func,y):
        func()
        z=y.clone()
        g,_=capture_graph(torch.musa,func)
        failures=0
        for i in range(a.checks):
            y.fill_(float("nan"))
            (g.replay if i%2 else func)()
            failures+=int(not torch.equal(y,z))
        r=contents[label]=inspect(label,z)
        r["unstable"]=failures
        print(ctx,label,r["l2"],r["worst"][1],failures,flush=True)
        return z
    execute("frozen",original,base)
    for label,p in [("r37",a.prior),("r44",a.current),("matched",a.fp)]:
        ws=verified(data,p)
        y=shape()
        z=execute(label,lambda:ws.run(y),y)
        contents[label].update(info=describe(ws))
        if label=="r44":
            save=a.output.with_suffix("")/str(ctx)
            save.mkdir(parents=True,exist_ok=False)
            torch.save(z.cpu(),save/(p.name+".pt"))
    c,d=stage.meta.cpu().reshape(2,4,128)
    def ratio(lo,hi):
        return (vv[lo:hi]-c).abs().amax(0)/d
    prev=ratio(64,8192)
    all_seen=ratio(64,stop)
    # 'oracle' reads future KV and cannot be used in production. 'prefix'
    # uses only the first 8192 keys, excluding the first protected page.
    for tag,amt in [("prefix",prev),("oracle",all_seen),("x2",2),("x4",4),("x16",16),("x64",64)]:
        if torch.is_tensor(amt):
            factor=torch.exp2(torch.ceil(torch.log2((amt/447.).clamp_min(1))))
        else:
            factor=torch.full_like(d,float(amt))
        temp=torch.stack((c,d*factor)).view(-1).to(stage.meta.device)
        y=shape()
        execute(tag,lambda:stage.run(y,temp),y)
        contents[tag].update(out_channels=int((all_seen>448*factor).sum()),max_factor=float(factor.max()),
                             revised_channels=int((factor>1).sum()))
    peaks=(vv[64:stop]-c).abs()/d
    j=int(peaks.argmax())
    return dict(layer=a.layer,context=ctx,tokens=stop-64,norm2=original_norm2,
                exceeded=int((peaks>448.).sum()),over_prefix=int((peaks[:8128]>448.).sum()),
                peak=float(peaks.max()),peak_position=[64+j//512,(j//128)%4,j%128],
                input=proof,checks=a.checks,arms=contents)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("current",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("fp",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--layer",type=int,default=16)
    p.add_argument("--checks",type=int,default=16)
    args=p.parse_args()
    assert args.layer not in (0,4,14,22,23,24,25,45)
    rows=[run(args,ctx) for ctx in (16384,24576,32768)]
    with args.output.open("x") as f:
        json.dump(dict(gpu=os.environ["PV_GPU"],rows=rows),f,allow_nan=False)
