"""Does changing the handoff between launch waves reduce tail waste?

Each configuration covers the same 512 stripes exactly once, in two calls.
Shape and contents of V are unchanged. Keep only conclusions from matched
operators, never substitute these device samples for the end-to-end report.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from probe_history import setup, full, SYMBOL, NATIVE, STEM, SdnnKernel, measure
from compact_live import _select_repairs_vectorized
from mixed_stripe_grid import _task_order
from pv_features import recent_layer, pairing

COUNTS=(224,)


def replay(root,idx,op,counts):
    state=torch.load(root/f"tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(state[t].cuda() for t in ("q","k","v","qs","ks"))
    ctx=k.size(1)
    assert not pairing(idx%48,ctx)
    orders={str(n):(_task_order(q.device,ctx,n,512),192) for n in counts}
    for split in (96,108,120,132,144,156,168,180,184,188,191):
        orders[f"224s{split}"]=(orders["224"][0],split)
    y=torch.empty((8192,32,128),dtype=torch.bfloat16,device=q.device)
    flags=torch.empty((16,32),dtype=torch.int32,device=q.device)
    old=full._native_kernel
    keep={}
    def callback(*values,clusters,cores):
        wave=values[14]//192
        if wave>1:
            return
        keep.update(num=values[6],mass=values[7],peak=values[9])
        order,split=orders[keep["key"]]
        global_tasks=order.numel()
        off=split if wave else 0
        actual=global_tasks-split if wave else split
        assert 0<actual<=192
        args=(*values[:11],order,values[12],global_tasks,off,*values[15:])
        op(*args,clusters=actual,cores=cores)
        keep["calls"]+=1
    full._native_kernel=lambda sym,dev:callback if sym==NATIVE else old(sym,dev)
    try:
        owner=full.build_compact(q,k,v,qs,ks,y,flags,SYMBOL,certified_v_gain=True,
                     layer=idx%48,refine_peak=recent_layer(idx%48,ctx))
    finally:
        full._native_kernel=old
    ready,mac,guard,_,post=owner.stages
    args=ready(prepare=True)
    def main(key):
        keep.update(key=key,calls=0)
        mac(args)
        assert keep["calls"]==2
    main("224")
    metadata={}
    for key,(order,split) in orders.items():
        for name in ("num","mass","peak"):
            keep[name].view(torch.int32).fill_(0x7fc13579)
        main(key)
        guard(args)
        post(args)
        frame={name:t.cpu() for name,t in dict(num=keep["num"],mass=keep["mass"],
            peak=keep["peak"],flags=flags,output=y).items()}
        for name in ("num","mass","peak"):
            assert not (frame[name].view(torch.int32)==0x7fc13579).any()
        if key=="224":
            reference=frame
        same={name:torch.equal(item.view(torch.uint8),reference[name].view(torch.uint8))
             for name,item in frame.items()}
        paired_peak=lambda p:p.reshape(-1,2).amax(dim=1)
        changed=int((paired_peak(frame["peak"])!=paired_peak(reference["peak"])).sum())
        updated=_select_repairs_vectorized(frame["flags"])
        metadata[key]=dict(launches=[split,order.numel()-split],same=same,
            max_pair_changes=changed,repairs=sum(len(g) for _,g in updated),
            digest=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest())
    timing=measure({name:lambda k=name: main(k) for name in orders})
    best=min(timing,key=lambda k:timing[k]["ms"])
    print("WAVE_SPLIT",idx,best,round(timing[best]["ms"],4),round(timing["224"]["ms"],4),
        sum(1 for v in metadata.values() if not v["same"]["flags"]),flush=True)
    return dict(timing=timing,checks=metadata)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--layers",type=int,nargs="+",default=[96,98,109,117,139,143,144,146,156,162,185,191])
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("wave_balance.json"))
    p.add_argument("--counts",type=int,nargs="+",default=COUNTS)
    cfg=p.parse_args()
    assert cfg.counts[0]==224 and all(128<=x<=256 for x in cfg.counts)
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    op=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    result=dict(binary=hashlib.sha256(op.blob).hexdigest(),items={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in cfg.layers:
            result["items"][idx]=replay(cfg.input,idx,op,cfg.counts)
            cfg.out.write_text(json.dumps(result,allow_nan=False))
