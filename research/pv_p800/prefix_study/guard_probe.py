"""Pinned short-prefill mass/risk buffers and adverse mass patterns."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import torch
import triton
import triton.language as tl
from triton.experimental import tle
from block_times import replay
from boundary import prepare,configure,capture
from prefix_cost import cells
import vector_guard_raw as original
import guard_payload


@triton.jit
def test(Mass,Forward,Peak,Parts,Minimum:tl.constexpr,Tasks:tl.constexpr):
    tle.raw.call(guard_payload.sweep_guard,(Mass,Forward,Peak,Parts,tl.full((),Minimum,tl.float32),
                 tl.program_id(0),tl.full((),Tasks,tl.int32)))


def probe(ctx):
    graphs,check,held,_,_,meta=prepare(ctx,0)
    task=graphs["custom"]
    task.with_host()
    check()
    ready,_,guard,_,_=task.known["launch"].stages
    args=ready()
    env=cells(guard)
    guard(args)
    upper=env["upper"].clone()
    mass=env["mass_buffer"].clone()
    parts=env["partial_flags"].clone()
    flag=env["guard"].clone()
    low=env["low"]
    forward=env["make"].forward.int()
    assert mass.numel()==262144 and upper.numel()==512 and parts.numel()==4096 and flag.numel()==512
    ref_parts=parts.clone()
    ref_flag=flag.clone()
    plans={}
    def both(n):
        if n==0:
            original._kernel()[(64,)](mass,forward,upper,parts,low,enable_fp_fusion=False)
        else:
            test[(512//n,)](mass,forward,upper,parts,low,n,enable_fp_fusion=False)
        original._merge_kernel()[(64,)](parts,flag,enable_fp_fusion=False)
    for t in (0,8,16,32,64,128):
        plans[str(t)]=capture(lambda:both(t))
    rows={}
    for key in ("real","safe","sparse","all"):
        if key!="real":
            mass.fill_(1.); upper.zero_()
            if key in ("sparse","all"):
                every=1 if key=="all" else 43
                mass.reshape(-1,512)[::every,1]=0.
                mass.reshape(-1,512)[::every,106]=65000.
                upper.view(-1)[::every]=1.e6
                mass.reshape(-1,512)[::every,357]=float("nan")
        parts.fill_(-1);flag.fill_(-1)
        plans["0"].replay()
        if key=="real":
            assert torch.equal(ref_flag,flag) and torch.equal(ref_parts,parts)
        a,b=flag.clone(),parts.clone()
        assert bool((a>=0).all()) and bool((b>=0).all())
        for t,fn in plans.items():
            parts.fill_(-1);flag.fill_(-1)
            fn.replay()
            assert torch.equal(flag,a) and torch.equal(parts,b),(key,t)
        timing=replay(plans)
        count=int((a!=0).sum().item())
        print("PX_GUARD_TIMING",ctx,key,count,{k:round(v["ms"]*1000,1) for k,v in timing.items()},flush=True)
        rows[key]=dict(exact=True,timing=timing,nonzero=count)
    task.with_host()
    check()
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    assert __debug__ and not a.out.exists()
    worker=configure()
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             source=sha256(Path("sweep_guard.xpu").read_bytes()).hexdigest(),data={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (8192,16384):
            doc["data"][n]=probe(n)
    a.out.write_text(json.dumps(doc,allow_nan=False)+"\n")
