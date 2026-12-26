"""Tiny independently seeded check of DMAO's rounding selector; no model change."""
from pathlib import Path
import hashlib
import json
from statistics import median

import torch
import vllm_xpu._C  # noqa
from launch_sdnn import SdnnKernel

if __name__=="__main__":
    torch.set_num_threads(4)
    op=SdnnKernel("round_dma","round_dma.xpubin")
    target=torch.arange(16).float()/16.
    frame=(target.repeat(40,1)[:,:,None]+torch.arange(64)[None,None,:]).contiguous().half().view(640,64)
    source=frame.cuda()
    dest=torch.full_like(source,-1,dtype=torch.int8)
    cycles=torch.zeros(1,dtype=torch.int64,device="cuda")
    report=dict(binary=hashlib.sha256(op.blob).hexdigest(),variants={})
    for mode in (-1,0,1):
        cases=[]
        samples=[]
        for n in (1,1,1,12,12,128,128,128,128,128):
            seed=4221 if len(cases)%2==0 else 8005
            if len(cases)==2:
                seed=4221
            dest.fill_(-1)
            op(source,dest,cycles,mode,seed,n,clusters=1,cores=8)
            obs=dest.cpu().float()
            assert not (obs==-1).any()
            cases.append(obs)
            if n==128:
                samples.append(cycles.item()/n)
        result=torch.stack(cases)
        freq=(result-frame.floor()).reshape(len(cases),40,16,64).mean((0,1,3))
        item=dict(mean_increment=freq.tolist(),different_vs_nearest=int(result.ne(frame.round()).sum()),
            out_of_bounds=int(((result>frame.ceil())|(result<frame.floor())).sum()),
            different_seed=int(cases[0].ne(cases[1]).sum()),same_seed=int(cases[0].ne(cases[2]).sum()),
            median_cycles=median(samples),elements=result.numel())
        report["variants"][mode]=item
        print("DMA_ROUND",mode,item)
    Path("rounded.json").write_text(json.dumps(report,allow_nan=False))
