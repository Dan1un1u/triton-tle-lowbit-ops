"""Isolated gathers on real 8K/16K address maps, with exact post-run checks."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import os
import json
import torch
import cohort_plan_position64 as cp
from prefix_mapping import mapped
from prefix_cost import cells
from boundary import prepare,capture,configure
from block_times import replay


def probe(ctx,mode):
    graphs,check,held,_,_,meta=prepare(ctx,0)
    task=graphs["custom"]
    task.with_host()
    check()
    ready=task.known["launch"].stages[0]
    raw=ready()
    make=cells(ready)["make"]
    inner=cells(make)
    env=cells(make.calibrate)
    perm=make.forward
    assert perm.numel()==262144 and perm.dtype==torch.int64
    source=env["source_s"]
    indices=cp.token_major_indices(perm.device)
    xsteps=inner["qs"]
    dense=inner["native_index"]
    assert xsteps.is_contiguous() and xsteps.shape==(32,8192),xsteps.shape
    extra=inner["positions"]
    assert torch.equal(extra,(dense%64).float()+1)
    bound=env["maxima"]+torch.log((env["masses"]*.99).clamp_min(1.)/.055)
    assert source.shape==extra.shape==(262144,)
    def first():
        return (xsteps.flatten().index_select(0,dense)*160000.,)
    def layout():
        ordered=xsteps.view(4,8,16,8,64).permute(2,0,3,1,4).contiguous().view(-1)
        return (ordered*160000.,)
    def normal():
        return (indices.index_select(0,perm),source.index_select(0,perm),
                bound.flatten().index_select(0,perm).view_as(bound),extra.index_select(0,perm))
    # The two indices are always <= 2**18, so packing them into FP32 is exact.
    def table():
        lookup=torch.stack((indices.float(),source,bound.flatten(),extra),dim=1)
        selected=lookup.index_select(0,perm)
        return (selected[:,0].long().contiguous(),selected[:,1].contiguous(),
                selected[:,2].contiguous().view_as(bound),selected[:,3].contiguous())
    # The int64 index_select(dim=1) diagnostic stalled in graph preparation.
    # Never replay that layout on the shared server.
    origin=cells(ready)["exponent_origin"]
    def reduced():
        idx,step,limits,pos=normal()
        return idx,step.half(),limits.view(-1,64).amin(dim=1)+origin,pos.half()
    refs=normal()
    compact=reduced()
    assert all(torch.equal(z,w) for z,w in zip(compact[1:],(raw[1],raw[2],raw[-1])))
    assert torch.equal(first()[0],source)
    assert torch.equal(refs[1].half(),raw[1]) and torch.equal(refs[3].half(),raw[-1])
    plans={"steps":first,"transpose":layout,"separate":normal,"stack":table}
    for tile in (64,256,512,1024,2048):
        plans["tle"+str(tile)]=lambda t=tile:mapped(perm,source,bound,t)
    plans["reduced"]=reduced
    if mode!="separate":
        for tile in (256,512,1024,2048):
            plans["fuse"+str(tile)]=lambda t=tile:mapped(perm,source,bound,t,origin,logical=mode=="logical")
    held_results={}
    captured={}
    def make_graph(fn,k):
        def itself():
            held_results[k]=fn()
        return capture(itself)
    def validate(k):
        ref=(source,) if k in ("steps","transpose") else refs
        if k=="reduced" or k.startswith("fuse"):
            ref=compact
        assert len(held_results[k])==len(ref)
        for t in held_results[k]:
            t.fill_(-1 if t.dtype==torch.int64 else float("nan"))
        captured[k].replay()
        for i,(trial,expected) in enumerate(zip(held_results[k],ref)):
            assert torch.equal(trial,expected),(ctx,k,i,trial.shape,expected.shape,int((trial!=expected).sum()))
    for k,fn in plans.items():
        print("PX_MAP_CAPTURE",ctx,k,flush=True)
        captured[k]=make_graph(fn,k)
        validate(k)
    timing=replay(captured)
    for k in plans:
        validate(k)
    print("PX_MAP",ctx,{k:round(v["ms"]*1e3,2) for k,v in timing.items()},flush=True)
    task.with_host()
    check()
    return dict(rows=262144,timing=timing,exact=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reduction",choices=("separate","logical","reshape"),default="separate")
    a=p.parse_args()
    assert __debug__ and not a.out.exists()
    worker=configure()
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],data={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for ctx in (8192,16384):
            doc["data"][ctx]=probe(ctx,a.reduction)
    a.out.write_text(json.dumps(doc,allow_nan=False)+"\n")
