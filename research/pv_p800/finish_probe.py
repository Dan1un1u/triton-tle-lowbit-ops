"""Compare restoration + final BF16 scatter on identical FP32 partial sums.

Numerical checks include non-finite output locations, deliberately stale
destinations and outputs after replay. A mismatched lane order is a negative
control and gets no timing. Does not time individual panels or model calls.
"""
import inspect
import json
import os
from pathlib import Path
from hashlib import sha256

import torch
import triton
import triton.language as tl
from triton.experimental import tle

from boundary import CONTEXTS, prepare, configure
from probe_history import measure, STEM
from normalize_direct_write import normalize_scatter
import pv_finish_raw


@triton.jit
def trial(X,D,Y,F,Rows:tl.constexpr,Group:tl.constexpr,Mode:tl.constexpr):
    tle.raw.call(pv_finish_raw.finish_pv_trial,(
        X,D,Y,F,tl.program_id(0),tl.full((),Group,tl.int32),
        tl.full((),Rows,tl.int32),tl.full((),Mode,tl.int32),
    ))


def evaluate(ctx):
    graphs,audit,held,vendor,_,meta=prepare(ctx,0)
    live=graphs["custom"]
    opts=inspect.getclosurevars(live.known["launch"].stages[-1]).nonlocals
    aug=opts["aug"]
    mass=opts["dummy"]
    order=opts["make"].forward
    rows=262144
    assert aug.shape==(rows,128)
    assert order.dtype==torch.int64 and order.is_contiguous()
    direct=torch.equal(order.flatten().cpu(),torch.arange(rows))
    out=torch.empty_like(held[-1])
    def execute(r,m):
        assert r%128==0 and rows%r==0
        args=aug,mass,out.view(torch.int32),order,rows,r
        if m<0:
            normalize_scatter[(rows//r,)](*args,enable_fp_fusion=False)
        else:
            trial[(rows//r,)](*args,m,enable_fp_fusion=False)
    execute(2048,-1)
    base=out.cpu().contiguous().view(torch.int16)
    admissible=torch.isfinite(base.view(torch.bfloat16))
    assert admissible.any()
    sentinel=0x7f85
    modes={}
    tests={"stock":lambda:execute(2048,-1)}
    for spec in range(9 if direct else 6):
        out.view(torch.int16).fill_(sentinel)
        execute(1024,spec)
        obs=out.cpu().contiguous().view(torch.int16)
        different=(obs!=base)&admissible
        bad=int((obs==sentinel).sum())
        m=modes[spec]=dict(finite_differences=int(different.sum()),
            finite_mask_equal=torch.equal(torch.isfinite(obs.view(torch.bfloat16)),admissible),
            unassigned=bad)
        print("DRAIN_BITS",ctx,spec,m,flush=True)
        if m["finite_differences"] or not m["finite_mask_equal"] or bad:
            continue
        for width in (512,1024,2048):
            tests[f"spec{spec}_{width}"]=lambda r=width,s=spec:execute(r,s)
    assert modes[0]["finite_differences"]==0
    clocks=measure(tests)
    for tag,fn in tests.items():
        out.view(torch.int16).fill_(sentinel)
        fn()
        obs=out.cpu().contiguous().view(torch.int16)
        assert not torch.any((obs!=base)&admissible),tag
        assert torch.equal(torch.isfinite(obs.view(torch.bfloat16)),admissible)
    best=min(clocks,key=lambda k:clocks[k]["ms"])
    print("DRAIN",ctx,direct,best,clocks[best]["ms"],clocks["stock"]["ms"],flush=True)
    live.with_host()
    audit()
    return dict(natural_order=direct,valid=int(admissible.sum()),contract=modes,ms=clocks)


if __name__=="__main__":
    worker=configure()
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                binary=sha256((Path("long_variant")/(STEM+".xpubin")).read_bytes()).hexdigest(),
                contexts={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for ctx in (8192,24576,16384,32768):
            result["contexts"][ctx]=evaluate(ctx)
            Path("drain.json").write_text(json.dumps(result,allow_nan=False))
