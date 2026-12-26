"""Cost floor for implementing the accuracy-favored per-query scale with EW passes."""
import json
import statistics
from pathlib import Path
import torch
import vllm_xpu._C
from launch_sdnn import SdnnKernel
from probe_tile import panels


def run(index):
    bank=panels(index)[0][2].clone()
    # Restore nontrivial, per-row amplitude after panel stabilization.
    scale=torch.linspace(.012,3.,64).half().view(1,1,64)
    p=bank.mul(scale)
    peak=p.amax(1)
    multiplier=(127./peak.float()).half()
    m=p.size(0)
    vectors=[x.cuda() for x in (p,multiplier)]
    results=[torch.empty_like(x,device="cuda") for x in (peak,peak,p)]
    ticks=torch.zeros((m,4),dtype=torch.int64,device="cuda")
    op=SdnnKernel("pv_rows","pv_rows.xpubin")
    timings=[]
    for i in range(7):
        for x in results:
            x.fill_(float("nan"))
        op(*vectors,*results,ticks,128,clusters=m,cores=8)
        high,weight,codes=(x.cpu().float() for x in results)
        timings.append(ticks.cpu()/128.)
    checks={}
    for name,ref,y in [("max",peak,high),("mass_fp16",p.float().sum(1),weight),
                       ("scale",p*multiplier[:,None,:],codes)]:
        assert y.isfinite().all()
        err=float((y-ref.float()).norm()/ref.float().norm())
        checks[name]=dict(l2=err,maximum=float((y-ref.float()).abs().max()),sample=y.flatten()[:5].tolist())
    times=torch.cat(timings[1:]).median(0).values.tolist()
    print("ROW_EW",index,times,checks)
    return dict(cycles=dict(zip(("peak","sum","multiply","empty"),times)),errors=checks)


if __name__=="__main__":
    torch.set_num_threads(4)
    rows={k:run(k) for k in [144,191]}
    Path("row-ew.json").write_text(json.dumps(rows,allow_nan=False))
