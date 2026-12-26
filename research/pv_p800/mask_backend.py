"""Compare production-layout causal masks from native TLE, standalone DSL and SDNN.

Keep all extra guard pages outside the kernels, require bitwise validity, then
measure only arms that proved correct. This is an addressing test, not PV.
"""
from pathlib import Path
import json
from hashlib import sha256
import os
import torch
import vllm_xpu._C  # noqa
import triton
import triton.language as tl
from pv_targeted import make_mask
from check_mixed_stripes_k512 import measure
from mask_trial import record


@triton.jit
def build(Loc,Masks,X:tl.constexpr):
    block=tl.program_id(0)
    lane=block//(32*X)
    page=(block//X)%32
    i=(block%X)*(256//X)+tl.arange(0,256//X)
    j=tl.arange(0,128)
    pos=tl.load(Loc+lane*128+j)
    valid=((page*256+i)[:,None]*32<=pos[None,:]).to(tl.float32)
    out=Masks+((lane*32+page+1)*256*128)
    tl.store(out+i[:,None]*128+j[None,:],valid)


def probe(lanes,report):
    torch.manual_seed(799+lanes)
    loc=torch.randint(0,8192*32,(lanes,128),dtype=torch.int32)
    loc[0,:10]=torch.tensor([0,31,32,33,255*32,256*32,300*32,8000*32,8191*32,8192*32-1])
    device=loc.cuda()
    first=torch.arange(8192)[None,:,None]*32
    ref=(first<=loc[:,None,:]).float().view(-1,256,128)
    summary=report[lanes]={}
    calls={}
    checkers={}
    def assess(fn,extras,nb,request,arm):
        item=summary[arm]={}
        opts=dict(enable_fp_fusion=False,num_stages=1)
        if request is not None:
            opts.update(is_sdnn=request)
        masks=torch.full((2+32*lanes,256,128),torch.nan,dtype=torch.float32,device="cuda")
        masks[0].fill_(1.)
        masks[-1].fill_(-1.)
        args=(device,masks,*extras)
        grid=(nb*lanes*32,)
        try:
            compiled=fn.warmup(*args,grid=grid,**opts)
        except Exception as exc:
            item["error"]=type(exc).__name__
            return
        item["route"]=compiled.metadata.is_sdnn
        if lanes==1:
            item["ir"]=record(compiled,"prod-"+arm)
        def launch():
            fn[grid](*args,**opts)
        def check():
            x=masks.cpu()
            assert (x[0]==1.).all() and (x[-1]==-1.).all()
            got=x[1:-1]
            return dict(n=got.numel(),written=int(torch.isfinite(got).sum()),
                        wrong=int((got!=ref).sum()),digest=sha256(got.numpy().tobytes()).hexdigest())
        launch()
        item.update(check())
        masks[1:-1].fill_(torch.nan)
        launch()
        item["stable"]=all(item[k]==v for k,v in check().items())
        if item["stable"] and not item["wrong"]:
            calls[arm]=launch
            checkers[arm]=check
    assess(make_mask,(),4,None,"native")
    for x in [1,4,8]:
        for requested in [False,True]:
            assess(build,(x,),x,requested,("sdnn" if requested else "dsl")+str(x))
    timing=measure(calls)
    for arm,t in timing.items():
        assert checkers[arm]()["wrong"]==0
        summary[arm]["timing"]=t
    print("MATCH_MASK",lanes,[(k,v.get("wrong"),round(v["timing"]["ms"],6) if "timing" in v else None)
                              for k,v in summary.items()],flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    log=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],cases={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in [1,4,8,16,32]:
            probe(n,log["cases"])
            Path("matched-masks.json").write_text(json.dumps(log,allow_nan=False))
