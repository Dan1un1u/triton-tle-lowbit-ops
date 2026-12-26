"""Output traffic AB. Reuse real pre-repair PV buffers. No surrogate random scores.

The layer-0 page images are from the same unmodified model pass as boundary.py.
Each epilogue receives the identical FP32 unnormalised output and denominator.
Do not label this device-only timing a model speedup.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import torch
from boundary import CONTEXTS, configure, prepare
from probe_history import measure
from normalize_direct_write import normalize_scatter
from compact_normalize import normalize_uncorrected_rows


def context(ctx):
    graphs, check, held, owners, verify, meta = prepare(ctx,0)
    graph = graphs["custom"]
    launch = graph.known["launch"]
    ready, main, guard, _, finish = launch.stages
    opts = inspect.getclosurevars(finish).nonlocals
    aug, mass = opts["aug"], opts["dummy"]
    forward = opts["make"].forward
    inverse = launch.shift_reference[1]
    n = aug.size(0)
    assert n==262144 and aug.shape==(n,128)
    assert torch.equal(inverse.flatten().long()[forward.flatten().long()].cpu(),torch.arange(n))
    y = held[-1].view(-1,128)
    assert y.data_ptr()==opts["dst"].data_ptr()
    forward=forward.long().contiguous()
    inverse=inverse.long().contiguous()
    indices=inverse.flatten().index_select(0,opts["index"])
    tmp=torch.empty_like(y)
    calls={}
    def stock():
        normalize_uncorrected_rows(aug,mass,tmp)
        torch.index_select(tmp,0,indices,out=y)
    calls["norm"]=lambda: normalize_uncorrected_rows(aug,mass,tmp)
    calls["select"]=lambda: torch.index_select(tmp,0,indices,out=y)
    calls["two"]=stock
    for rows in (512,1024,2048,4096):
        calls["direct"+str(rows)]=lambda r=rows: normalize_scatter[(n//r,)](
            aug,mass,y.view(torch.int32),forward,n,r,enable_fp_fusion=False)
    stock()
    ref=y.cpu().contiguous()
    good=torch.isfinite(ref)
    assert good.any()
    comparisons={}
    for label,fn in calls.items():
        if label in ("norm","select"):
            continue
        y.view(torch.int16).fill_(-2053)
        fn()
        a=y.cpu()
        valid=not (a[good]!=ref[good]).any() and torch.equal(torch.isfinite(a),good)
        if not valid:
            raise AssertionError((ctx,label,int((a[good]!=ref[good]).sum())))
        comparisons[label]=True
    result=measure(calls)
    # Re-establish the correct rows after the deliberately separate suffix tests.
    graph.with_host()
    check()
    print("ENDPOINT",ctx,{k:round(v["ms"]*1000,3) for k,v in result.items()},flush=True)
    return dict(ms=result,finite=int(good.sum()),checked=ref.numel(),
                equal_on_finite=comparisons,repairs=meta["repairs"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=Path("epilogue.json"))
    args=cli.parse_args()
    torch.set_num_threads(4)
    worker=configure()
    result=dict(board=hashlib.sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                contexts={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for size in CONTEXTS:
            result["contexts"][size]=context(size)
            args.out.write_text(json.dumps(result,allow_nan=False))
