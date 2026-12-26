"""Decision granularity versus V reuse in the production K640 layout.

Sample whole pairs of adjacent 512-query regions, never independent random
rows. Every statistic concerns complete 64x640 banks in the history. The
same-index regrouping is a counterfactual: it would need a new causal tail.
This script never times an XPU kernel.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from pv_rounding import fast_weights

LEVELS=(-16,-15,-14,-13)


def estimate(state,layer,groups=3):
    q,k,qs,ks=(state[key] for key in ("q","k","qs","ks"))
    ctx=k.size(1)
    assert 24576<=ctx<=32768 and q.dtype==k.dtype==torch.int8
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    row=layout[torch.argsort(state["inverse"].flatten().long())].view(16,4,8,8,64)
    center=state["center"].view_as(row)
    assert (center[...,:1]==center).all()
    q=q.reshape(-1,128).float()
    qs=qs.flatten()
    result=[]
    for h in range(4):
        key=k[h].float().T.contiguous()
        stats={str(e):dict(n=0,within=0,covered=0,both_halves=0,entire_pair=0,
                   same_head=0,mixed_v=0,intrinsic=0,zeros=0,oracle_head=0,dist=[0]*17) for e in LEVELS}
        for slot in range(groups):
            win=(slot*5+layer*3+h)%14
            n=(ctx-8192+win*512)//640-1
            probes=[]
            for di in range(4):
                start=(3*di+layer+h)%4*2
                idx=row[win,h,start:start+2].reshape(-1)
                anchor=center[win,h,start:start+2].reshape(-1)
                assert (idx//65536==h).all()
                parts=[]
                for i in range(0,1024,256):
                    cols=slice(640,640*(n+1))
                    block=idx[i:i+256]
                    dot=q[block]@key[:,cols]
                    x=fast_weights(dot,qs[block,None],ks[h,None,cols],anchor[i:i+256,None],
                                   torch.tensor(False),0.,torch.tensor(True))
                    peak=x.view(4,64,n,640).amax((1,3))
                    peak.nan_to_num_(65504,65504,65504)
                    parts.append(peak)
                probes.append(torch.cat(parts))
            # [four task pairs, two segments, eight banks, n key tiles]
            raw=torch.stack(probes).view(4,2,8,n)
            for e in LEVELS:
                rec=stats[str(e)]
                active=raw<=2.**e
                count=active.sum((1,2))
                rec["n"]+=count.numel()
                rec["covered"]+=int(active.sum())
                rec["zeros"]+=int((raw==0.).sum())
                rec["entire_pair"]+=int((count==16).sum())
                rec["mixed_v"]+=int(((count>0)&(count<16)).sum())
                rec["both_halves"]+=int(active.view(4,2,4,2,n).all(-2).sum())
                rec["within"]+=int(active.all(-2).sum())
                # Combine banks with the same ordinal within a KV group
                # across all eight segments of this causal window.
                lanes=active.permute(2,0,1,3).reshape(8,8,n)
                rec["same_head"]+=int(lanes.all(1).sum())
                rec["intrinsic"]+=int(lanes.sum(1).square().sum())
                # Maximum full 16-bank panels after arbitrary reordering.
                rec["oracle_head"]+=int((active.sum((0,1,2))//16).sum())
                rec["dist"]=[x+y for x,y in zip(rec["dist"],torch.bincount(count.flatten(),minlength=17).tolist())]
        result.append(stats)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--groups",type=int,default=1)
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    torch.set_num_threads(3)
    rows={}
    for i in range(96+a.rank,192,a.workers):
        state=torch.load(a.input/f"tail-layer-{i}.pt",map_location="cpu",weights_only=True)
        rows[i]=estimate(state,i,a.groups)
        tmp=a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows,allow_nan=False))
        tmp.replace(a.output)
        print("SHARING",i,flush=True)
