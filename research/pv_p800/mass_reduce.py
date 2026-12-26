"""Compare EW reductions with exact FP64 sums and one-round FP16 sums."""
import json
from hashlib import sha256
from pathlib import Path
import os
import torch
import vllm_xpu._C  # noqa
from launch_sdnn import SdnnKernel
from partial_path import inputs,N


def check(kernel,act,streams,mode):
    half=act.float().half().contiguous()
    wide=half.float().reshape(N,640,2,32).transpose(1,2).contiguous()
    target=half[:,:streams].double().sum(1)
    if streams<640 and mode:
        # FP32 uses streams as bank pitch. Compact each bank first.
        wide[:]=torch.cat([wide[:,:,:streams].contiguous().reshape(N,-1),
                           torch.zeros(N,(640-streams)*64)],dim=1).view_as(wide)
    p=half.cuda()
    f=wide.cuda()
    out=torch.zeros((N,64),device="cuda",dtype=torch.float32)
    ticks=torch.empty((N,2),device="cuda",dtype=torch.int64)
    loops=96
    clocks=[]
    print("EW_PROBE", mode, streams, flush=True)
    for rep in range(7):
        out.fill_(-10.)
        kernel(p,f,out,ticks,streams,loops,mode,clusters=N,cores=8)
        raw=out.cpu()
        t=ticks.cpu()
        assert (t[:,1]==loops).all() and (t[:,0]>0).all()
        clocks.append(t[:,0].double()/loops)
    def compare(z):
        d=z.double()
        a=d-target
        return dict(invalid=int((~torch.isfinite(d)).sum()),
                    l2=float(a.norm()/target.norm()) if torch.isfinite(a).all() else None,
                    max_abs=float(a.abs().amax()) if torch.isfinite(a).all() else None,
                    equals_rn_half=int((target.half().double()==d).sum()))
    return dict(wide=compare(raw),half=compare(raw.view(torch.float16)[:,:64]),
        second_bank_unchanged=bool((raw[:,32:]==-10.).all()),
        cycles=float(torch.cat(clocks).median()),calls=N*len(clocks),
        peak=float(target.amax()),expected_half_overflows=int((target>65504.).sum()))


if __name__=="__main__":
    kernel=SdnnKernel("mass_reduce","mass_reduce.xpubin")
    data=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
              binary=sha256(kernel.blob).hexdigest(),results={})
    # Synthetic marker rows distinguish bank order and arithmetic.
    probe=(torch.arange(1,65).float()/512.).expand(N,640,-1).clone()
    for idx in ("ramp",144,191):
        x=probe if idx=="ramp" else inputs(idx)[0][:,0]
        for mode in (0,1):
            for streams in ((64,320,640) if idx=="ramp" else (640,)):
                row=check(kernel,x,streams,mode)
                name=f"{idx}-{mode}-{streams}"
                data["results"][name]=row
                print("SSREDUCE",name,row,flush=True)
                Path("mass_reduce.json").write_text(json.dumps(data,allow_nan=False))
