"""Change only how many active lanes a production sort workgroup uses.

Same stable 512-row histogram, 256 buckets, head/position segmentation,
scratch, arithmetic and TLE invocation. No independent native launch.
"""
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
from cohort_buckets import _vector_kernel
import region_payload


@triton.jit
def regions(maxima,forward,inverse,Work:tl.constexpr):
    tle.raw.call(region_payload.sweep_regions,
                 (maxima,forward,inverse,tl.program_id(0),tl.full((),256,tl.int32),tl.full((),Work,tl.int32)))


def probe(ctx):
    graphs,check,held,_,_,meta=prepare(ctx,0)
    task=graphs["custom"]
    assert not meta["repairs"]
    task.with_host()
    check()
    ready=task.known["launch"].stages[0]
    make=cells(ready)["make"]
    maxima=cells(make.calibrate)["maxima"]
    assert maxima.shape==(512,512)
    args=ready()
    assert cells(make)["vector_buckets"]
    x=torch.empty(512*512,dtype=torch.int32,device=maxima.device)
    y=torch.empty_like(x)
    ref=_vector_kernel()
    timing={"stock":capture(lambda:ref[(64,)](maxima,x,y,256,enable_fp_fusion=False))}
    timing["stock"].replay()
    a,b=x.clone(),y.clone()
    assert torch.equal(a.long(),make.forward)
    assert torch.equal(b,args[3].int())
    cpu_a=a.cpu()
    cpu_b=b.cpu()
    assert torch.equal(cpu_a[cpu_b.long()],torch.arange(len(a),dtype=torch.int32))
    def match(g):
        x.fill_(-1)
        y.fill_(-1)
        g.replay()
        assert torch.equal(x,a) and torch.equal(y,b)
    for n in (4,8,16,32,64,128):
        timing[str(n)]=capture(lambda:regions[(512//n,)](maxima,x,y,n,enable_fp_fusion=False))
        match(timing[str(n)])
    out=replay(timing)
    for g in timing.values():
        match(g)
    task.with_host()
    check()
    print("PX_REGION",ctx,{k:round(v["ms"]*1000.,2) for k,v in out.items()},flush=True)
    return dict(rows=len(a),timing=out,forward_inverse_verified=True)


if __name__=="__main__":
    opt=argparse.ArgumentParser()
    opt.add_argument("--out",type=Path,required=True)
    a=opt.parse_args()
    assert __debug__ and not a.out.exists()
    worker=configure()
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             source=sha256(Path("sweep_regions.xpu").read_bytes()).hexdigest(),data={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for ctx in (8192,16384):
            doc["data"][ctx]=probe(ctx)
    a.out.write_text(json.dumps(doc,allow_nan=False)+"\n")
