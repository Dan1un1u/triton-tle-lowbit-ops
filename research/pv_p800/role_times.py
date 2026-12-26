"""Compare a byte-identical control with a separately instrumented K640 launch.

The measured role times include contention. They must not be summed across roles.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from probe_history import setup, full, SYMBOL, NATIVE, STEM, SdnnKernel, _mixed_launch, measure
from check_mixed_stripes_k512 import _task_order
from pv_features import recent_layer

STAGES = {
    "dmao_p": ("ew_wait","code_slot_wait","encode_p","first_v_wait"),
    "dmai_k": ("k_slot_wait","scale_slot_wait","load_k_issue","load_scale_and_drain"),
    "pack_k": ("k_load_wait","k_slot_wait","pack_k","scale_broadcast","expanded_scale_wait"),
    "qk": ("k_ready_wait","score_slot_wait","qk"),
    "pv": ("p_ready_wait","v_ready_wait","pv"),
    "ew": ("qk_ready_wait","scale_wait","scale_lut","mask"),
    "dmai_v": ("v_slot_wait","load_fp16","pack_fp16","load_encode_int8","pack_int8","scratch_release_wait"),
    "pack_p": ("code_wait","p_slot_wait","fp16_shuffle","int8_shuffle","fp16_wait")
}


def stats(ticks,tasks):
    result={}
    for key,idx in [("paired",tasks<0),("single",tasks>=0)]:
        series=ticks[idx].double()
        result[key]={}
        for i,(label,names) in enumerate(STAGES.items()):
            table=series[:,i]
            span=table[:,10]
            assert bool((span>0).all()) and bool((table[:,11]>0).all()), (key,label)
            denominator=float(span.sum())
            vals={name:dict(median_cycles=float(table[:,j].median()),share=float(table[:,j].sum())/denominator,
                            per_step=float(table[:,j].sum()/table[:,11].sum())) for j,name in enumerate(names)}
            assert sum(v["share"] for v in vals.values())<=1.001,(label,vals)
            result[key][label]=dict(span=float(span.median()),n=int(idx.sum()),
                                    start_wait=float(table[:,9].median()),ranges=vals)
    return result


def run(layer,inputs):
    frame=torch.load(inputs/f"tail-layer-{layer}.pt",map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(frame[key].cuda() for key in ("q","k","v","qs","ks"))
    ctx=k.shape[1]
    assert ctx==32768
    tasks=_task_order(q.device,ctx,224)
    ticks=torch.zeros((len(tasks),8,12),device=q.device,dtype=torch.int64)
    ops={"production":SdnnKernel(STEM, Path("long_variant")/(STEM+".xpubin")),
         "clocked":SdnnKernel("p800_pv_clocked", Path("p800_pv_clocked.xpubin"))}
    report=dict(hashes={key:hashlib.sha256(handler.blob).hexdigest() for key,handler in ops.items()})
    old=full._native_kernel
    out=torch.empty((8192,32,128),dtype=torch.bfloat16,device=q.device)
    guard=torch.empty((16,32),dtype=torch.int32,device=q.device)
    def loader(symbol,device):
        if symbol!=NATIVE:
            return old(symbol,device)
        def launch(*args,clusters,cores):
            if active=="production":
                ops[active](*args,clusters=clusters,cores=cores)
            else:
                ops[active](*args,ticks,clusters=clusters,cores=cores)
            dump.update(mass=args[7],peak=args[9])
        return _mixed_launch(launch,device,ctx,224)
    active="production"
    dump={}
    full._native_kernel=loader
    try:
        execute=full.build_compact(q,k,v,qs,ks,out,guard,SYMBOL,certified_v_gain=True,layer=layer%48,refine_peak=recent_layer(layer%48,ctx))
    finally:
        full._native_kernel=old
    ready,matrix,*_=execute.stages
    args=ready(prepare=True)
    observed={}
    def call(name):
        nonlocal active
        active=name
        matrix(args)
    for name in ops:
        active=name
        execute(prepare=True)
        torch.cuda.synchronize()
        observed[name]={k:x.cpu() for k,x in dict(out=out,guard=guard,**dump).items()}
    report["equal"]={k:torch.equal(x,observed["clocked"][k]) for k,x in observed["production"].items()}
    assert all(report["equal"].values()), report["equal"]
    report["timing"]=measure({n:(lambda n=n:call(n)) for n in ops})
    report["phases"]=stats(ticks.cpu(),tasks.cpu())
    print("ROLE_CYCLES",layer,{n:round(z["ms"],4) for n,z in report["timing"].items()})
    for kind,rows in report["phases"].items():
        print(kind,{n:[round(v["share"]*100,1) for v in z["ranges"].values()] for n,z in rows.items()})
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,default=Path("/input"))
    p.add_argument("--layers",type=int,nargs="+",default=[144,191])
    p.add_argument("--out",type=Path,default=Path("roles.json"))
    args=p.parse_args()
    setup()
    records={}
    for layer in args.layers:
        records[layer]=run(layer,args.inputs)
        args.out.write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
