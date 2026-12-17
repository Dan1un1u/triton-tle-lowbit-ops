"""CPU-only test of whether adjacent pages can share P scales at matrix granularity."""
from pathlib import Path
import json
import torch
from screen import run
import sys

stats = {}
def evaluate(p, v, raw, tile, chip, meta, cache):
    vc, sv=cache
    ref=p@v
    peak=p.reshape(-1,128,2,128).amax(-1)
    hi=peak.amax(-1)
    lo=peak.amin(-1)
    visible=hi>0
    for threshold in (1., 2., 4., 8., 16., 64., float("inf")):
        for group in (1,128):
            if threshold==float("inf"):
                merge=visible
            else:
                ok=(hi<=lo*threshold) | (~visible)
                if group==128:
                    # Tile = 64 tokens x two adjacent heads. Preserve each KV group.
                    ok=ok.view(64,4,2,-1).all(0,keepdim=True).all(2,keepdim=True).expand(64,4,2,-1).reshape_as(hi)
                merge=visible & ok
            step=torch.where(merge[...,None], hi[...,None], peak).clamp_min(1e-30)/127.
            code=(p.view(-1,128,2,128)/step[...,None]).clamp_max(127).half().round().float()
            recovered=(code*step[...,None]).reshape_as(p)
            val=(recovered@vc)*sv
            renorm=val/recovered.sum(-1,keepdim=True)
            key=f'{threshold:g}-{group}'
            row=stats.setdefault(key,torch.zeros(5,dtype=torch.float64))
            row+=torch.tensor([ref.square().sum(),(val-ref).square().sum(),(renorm-ref).square().sum(),merge.sum(),visible.sum()],dtype=torch.float64)

with torch.inference_mode():
    torch.set_num_threads(2)
    for rank in (0,1):
        starts=range(256,8192,1024) if '--holdout' in sys.argv else (0,4096,8128)
        for start in starts:
            run(Path(f'/fixtures/rank{rank}-layer2.pt'),'910c',torch.arange(start,start+64),evaluate)
for key,(norm,error,errnorm,n,total) in stats.items():
    print(json.dumps(dict(rule=key,merge=float(n/total),raw_l2=float((error/norm).sqrt()),renorm_l2=float((errnorm/norm).sqrt()))))
