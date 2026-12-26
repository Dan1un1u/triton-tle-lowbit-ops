"""Test ownership on one real page set. This is not a performance test."""
import argparse
import gc
import json
from pathlib import Path
import weakref

import torch
from boundary import configure
from probe_history import full, SYMBOL


def test(ctx,frame,count):
    q,k,v,qs,ks=(frame[key].cuda() for key in ("q","k","v","qs","ks"))
    out=torch.empty((8192,32,128),dtype=torch.bfloat16,device=q.device)
    flags=torch.empty((16,32),dtype=torch.int32,device=q.device)
    def call():
        work=full.build_compact(q,k,v,qs,ks,out,flags,SYMBOL,certified_v_gain=True)
        work()
        return weakref.ref(work)
    call()
    torch.cuda.synchronize()
    gc.collect()
    data=[]
    witnesses=[]
    gc.disable()
    try:
        for i in range(count):
            f=call()
            torch.cuda.synchronize()
            witnesses.append(f)
            data.append([torch.cuda.memory_allocated(),sum(x() is not None for x in witnesses)])
        gc.collect()
        after=torch.cuda.memory_allocated()
    finally:
        gc.enable()
    result=dict(measures=data,allocated_post_gc=after,bytes_held_by_cycles=data[-1][0]-after)
    print("LIVE_CLOSURES",ctx,result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--count",type=int,default=10)
    args=parser.parse_args()
    configure()
    data=torch.load("/input/tail-layer-144.pt",map_location="cpu",weights_only=True)
    r=test(32768,data,args.count)
    Path("lifetime.json").write_text(json.dumps(r,allow_nan=False))
