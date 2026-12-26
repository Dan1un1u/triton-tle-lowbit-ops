"""Isolate guard sensitivity to the 16K peak-only mass in the production kernel."""
import argparse
import json
from pathlib import Path
import torch

from boundary import configure
from probe_history import full, cal, SYMBOL
from compact_live import _select_repairs_vectorized


def run(src,calls):
    state=torch.load(src,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(state[key].cuda() for key in ("q","k","v","qs","ks"))
    n=k.size(1)
    assert n==16384
    low=.05/16.
    seen={}
    save={}
    results={}
    sample=torch.arange(0,8192,64)[:,None]*32+torch.arange(32)[None,:]
    sample=sample.flatten()
    raw=q.cpu().permute(1,0,2).reshape(-1,128)[sample]
    row_step=qs.cpu().view(32,8192).T.reshape(-1)[sample,None]
    real=[]
    for h in range(4):
        idx=(sample%32//8)==h
        verts=v[h].cpu().float()
        x=raw[idx].float()@k[h].cpu().float().T
        z=x*row_step[idx]*ks[h].cpu()[None,:]
        z.masked_fill_(torch.arange(n)[None,:]>8192+sample[idx,None]//32,-torch.inf)
        real.append(z.softmax(1)@verts)
    truth=torch.cat(real)
    old=full._native_kernel
    def loader(symbol,device):
        handle=old(symbol,device)
        if symbol!="p800_critical_early_kv": return handle
        def invoke(*args,**options):
            seen["mass"]=args[7]
            seen["peak"]=args[9]
            handle(*args,**options)
        return invoke
    full._native_kernel=loader
    try:
        for multiplier in calls:
            cal.PEAK_MASS_MULTIPLIER=float(multiplier)
            guard=torch.empty((16,32),dtype=torch.int32,device=q.device)
            out=torch.empty((8192,32,128),dtype=torch.bfloat16,device=q.device)
            work=full.build_compact(q,k,v,qs,ks,out,guard,"p800_compact_writeback_bank_anchor",
                                    certified_v_gain=True)
            work()
            plan=_select_repairs_vectorized(guard.cpu())
            weights=seen["mass"].cpu().view(-1)
            upper=seen["peak"].view(-1).cpu().repeat_interleave(512)
            flagged=torch.zeros((32,64),dtype=torch.bool)
            for pos,tiles in plan:
                for head,tile in tiles: flagged[head,pos//128+tile]=True
            tested=~flagged[sample%32,sample//32//128]
            tested=torch.cat([tested[sample%32//8==h] for h in range(4)])
            x=out.cpu().view(-1,128)[sample].float()
            y=torch.cat([x[sample%32//8==h] for h in range(4)])
            err=float((y-truth)[tested].norm()/truth[tested].norm().clamp_min(1.e-12))
            data=dict(windows=len(plan),tiles=int(flagged.sum()),sampled_rows=int(tested.sum()),fast_vs_stable_l2=err,
                      low=int((weights<low).sum()),zero=int((weights==0).sum()),
                      upper=int(((weights>=64000)&(upper>=64000)).sum()),
                      nonfinite=int((~torch.isfinite(weights)).sum()),
                      peaks=int((upper>=64000).sum())//512,
                      mass_quantiles=torch.quantile(weights[torch.isfinite(weights)],torch.tensor([.0,.1,.25,.5,.9,.99,1.])).tolist())
            if multiplier==4:
                c,inv=work.shift_reference
                data.update(matches_plan=state["repair_plan"]==plan,
                            same_order=torch.equal(state["inverse"].reshape(-1),inv.cpu().reshape(-1)),
                            same_anchor=torch.equal(state["center"].reshape(-1,64)[:,0],c.cpu().reshape(-1)))
            print("GUARD_MASS",src.name,multiplier,data)
            results[multiplier]=data
    finally:
        full._native_kernel=old
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dir",type=Path,default=Path("live-tensors"))
    p.add_argument("--layers",type=int,nargs="+",default=[48,95])
    p.add_argument("--out",type=Path,default=Path("calibration.json"))
    a=p.parse_args()
    configure()
    result={}
    for i in a.layers:
        result[i]=run(a.dir/f"tail-layer-{i}.pt",[4,2,1,.5,8])
        a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
