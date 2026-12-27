"""Paired R44 vs R51 graph replay, all three contexts, frozen upstream.

Run explicitly via run.sh check_prefix51.py, never during unit test discovery.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from graph import capture_graph, native, read, time_graphs
from headroom import Scaled
from prefix51 import Budget
from probe31 import describe
from runtime import Workspace
from v_policy import WIDE, ZeroCenter
import seal
from envelope51 import choose


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest()


def run(layer,ctx,paths,spec,out,memo,prof):
    data=read(ctx,layer)
    q,k,v,table,seq,offsets,ctx,scale=data
    ids=table[0,:ctx//64].long().cpu()
    assert len(ids.unique())==len(ids)
    vs=v.scales.cpu().index_select(0,ids).flatten(0,1)
    logical=v.codes.cpu().index_select(0,ids).flatten(0,1).float()*vs[...,None]
    center,base,_,factor,_=choose(logical,layer==0)
    def buf():
        return torch.empty_like(q.codes,dtype=torch.bfloat16)
    y=buf()
    assert native.prefill_paged_attention(q,k,v,table,seq,offsets,y,ctx,scale)
    original=y.cpu().float()
    assert torch.isfinite(original).all()
    row=dict(layer=layer,context=ctx,norm2=original.square().sum().item(),
             step_exponents=torch.bincount(factor.log2().int().reshape(-1)).tolist(),arms={})
    ng=ctx-8192+(8191//480)*480
    stop=(ng//64)*64
    assert stop==ctx-64
    cls=ZeroCenter if layer==0 else Scaled if layer in WIDE else Workspace
    ops={}
    results={}
    for name,impl in (("r44",cls),("bit1",Budget)):
        w=impl(data,*paths,spec["variant"],spec["block"],spec["cols"])
        if name=="r44" and layer in WIDE:
            w.factor=16
        if name=="bit1":
            w.zero=(layer==0)
        w.calibrate()
        c,d=w.meta.cpu().reshape(2,4,128)
        torch.testing.assert_close(c,center,rtol=3.e-5,atol=2.e-6)
        target=(factor if name=="bit1" else 16. if layer in WIDE else 1.)*base
        torch.testing.assert_close(d,target,rtol=2.e-6,atol=1.e-10)
        if ctx==16384:
            memo[name]=w.meta.clone()
        else:
            assert torch.equal(memo[name],w.meta)
        mag=(logical[64:stop]-c).abs()/d
        pre=float(mag[:8128].max())
        if name=="bit1":
            assert pre<=224.01
        a=buf()
        def execute(ws=w,target=a,prior=None if ctx==16384 else memo[name]):
            return ws.run(target,prior)
        ref=execute().clone()
        g,_=capture_graph(torch.musa,execute)
        for i in range(4):
            w.state.fill_(float("nan"))
            a.fill_(float("nan"))
            g.replay()
            assert torch.equal(ref,a)
        z=results[name]=ref.cpu()
        assert torch.isfinite(z.float()).all()
        delta=(z.float()-original).square().sum((0,2))
        row["arms"][name]=dict(digest=digest(z),l2=math.sqrt(delta.sum().item()/row["norm2"]),
                               head_error2=delta.tolist(),over=int((mag>448.).sum()),
                               tiny=int(((mag<2.**-6)&(mag!=0.)).sum()),
                               max_in_prefix=pre,max_v=float(mag.max()),hashes=describe(w)["hashes"])
        ops[name]=execute
    assert row["arms"]["r44"]["hashes"]==row["arms"]["bit1"]["hashes"]
    row["changed"]=int((results["r44"]!=results["bit1"]).sum())
    row["difference_l2"]=float((results["r44"].float()-results["bit1"].float()).norm()/original.norm())
    if prof:
        row["timing"]=time_graphs(ops,51,6)
        sub=out/f"{layer}-{ctx}"
        sub.mkdir(mode=0o700)
        torch.save(results["bit1"],sub/(spec["variant"]+".pt"))
    print(layer,ctx,row["changed"],*[round(r["l2"],7) for r in row["arms"].values()],flush=True)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument("recipe",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--layers",nargs="+",type=int,default=list(range(48)))
    a=p.parse_args()
    assert a.out.is_absolute() and not a.out.exists()
    a.out.mkdir(mode=0o700)
    spec=seal.verify(a.recipe)
    paths=[p/"candidate.so" for p in seal.paths(a.recipe)]
    rows=[]
    for layer in a.layers:
        assert 0<=layer<48
        if layer in (4,14,45):
            continue
        memo={}
        for ctx in (16384,24576,32768):
            rows.append(run(layer,ctx,paths,spec,a.out,memo,layer in (0,16,23,26,47)))
    result=dict(gpu=os.environ["PV_GPU"],cases=rows,variant=spec["variant"],
                diagnostic=hashlib.sha256(Path(__file__).with_name("prefix51.py").read_bytes()).hexdigest())
    with (a.out/"pairs.json").open("x") as f:
        json.dump(result,f,allow_nan=False)


if __name__=="__main__":
    main()
