"""Matched K640 inputs across all layers. Private diagnostic, not model timing.

Use one calibrated request, full rows and real fallbacks. Reuse the *same*
QK/EW binary, replacing only the four panel limits between launches.
A cap of zero keeps the arithmetic floating without changing the dispatcher.
Compare shape/packing separately, as different bank grouping can alter the
FP16 exponent and cause repairs even without integer PV.
"""
import argparse
import hashlib
import json
import os
import math
from pathlib import Path
import torch
from probe_history import setup, full, cal, SYMBOL, NATIVE, STEM, SdnnKernel, _mixed_launch, measure
from compact_live import _select_repairs_vectorized
from pv_features import direct_heads, recent_layer, COUNT, POLICY, budget_matrix
from pv_caps import BY_PLAN
from pv_repair import grouped


def delta(a,b):
    t=(a.float()-b.float()).flatten()
    u=b.float().flatten()
    return [float(torch.dot(t,t)),float(torch.dot(u,u))]


def group_delta(a,b):
    return [delta(a[:,h*8:(h+1)*8],b[:,h*8:(h+1)*8]) for h in range(4)]


def run(path,layer,kernel,plans,clock,tuned=False,clamp=False):
    s=torch.load(path,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(s[key].cuda() for key in ("q","k","v","qs","ks"))
    assert k.size(1) in (24576,32768) and q.shape==(32,8192,128)
    device=q.device
    out=torch.empty((8192,32,128),device=device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=device,dtype=torch.int32)
    old=full._native_kernel
    hook={}
    def wrapper(name,d):
        if name!=NATIVE:
            return old(name,d)
        def actual(*args,clusters,cores):
            hook["control"]=args[-1]
            kernel(*args,clusters=clusters,cores=cores)
        return _mixed_launch(actual,d,k.size(1),224)
    full._native_kernel=wrapper
    calls={}
    result={}
    try:
        orders=[("tuned",direct_heads(layer%48))] if tuned else [("cohort",False),("head",True)]
        for order,direct in orders:
            cal.HEAD_ROWS=direct
            compute=full.build_compact(q,k,v,qs,ks,out,flags,SYMBOL,
                                       certified_v_gain=True,layer=layer%48,
                                       refine_peak=recent_layer(layer%48,k.size(1)))
            ready,mac,guard,_,finish=compute.stages
            args=ready(prepare=True)
            mac(args)
            caps=hook.pop("control")
            assert len(caps)==12 and list(caps[8:].cpu().tolist())==list(budget_matrix(POLICY)[layer%48])
            if direct_heads(layer%48,direct):
                assert torch.equal(args[3].cpu().flatten(),torch.arange(32*8192,dtype=torch.int32))
            variants={"fp":[0]*4}
            for idx in plans:
                if POLICY>=16:
                    assert not (clamp or COUNT or idx in (11,12,14))
                    row=budget_matrix(idx)[layer%48] if idx>0 else (-idx,)*4
                    if idx<16:
                        row=[(m<<12)+m for m in row]
                    variants[str(idx)]=list(row)
                elif idx in (-100, -101, -102):
                    rule, ceiling={-100:(1,3),-101:(8,2),-102:(9,4)}[idx]
                    variants[f"{rule}c{ceiling}"]=[min(x,ceiling) for x in BY_PLAN[rule-1][layer%48]]
                else:
                    variants[str(idx)]=list(BY_PLAN[idx-1][layer%48]) if idx>0 else [-idx]*4
            if clamp:
                assert COUNT>0
                variants={k:[min(x,COUNT) for x in budget] for k,budget in variants.items()}
            if clock:
                calls[order+"_preparation"]=lambda fn=ready: fn(prepare=True)
            for tag,budget in variants.items():
                if POLICY>=16:
                    assert all(0<=word<2**24 for word in budget)
                    descriptors=[(word>>(12*(layer//48-2)))&4095 for word in budget]
                    spans=[[1+(x>>6),x&63] for x in descriptors]
                    assert all(sum(span)<=(k.size(1)-8192)//640 for span in spans)
                else:
                    assert min(budget)>=0 and max(budget)<=COUNT
                choice=torch.tensor(budget,device=device,dtype=torch.float32)
                caps[8:].copy_(choice)
                out.fill_(float("nan"))
                mac(args)
                guard(args)
                finish(args)
                status=flags.cpu()
                repairs=_select_repairs_vectorized(status)
                repair=None
                if repairs:
                    repair=grouped(q,k,v,qs,ks,repairs,out,bucketed=True)
                    repair()
                measured=out.cpu()
                assert torch.isfinite(measured).all()
                if tag=="fp":
                    base=measured
                    if not direct or tuned:
                        standard=base
                observation=dict(caps=budget,tiles=sum(len(t) for _,t in repairs),
                     windows=len(repairs),pivot=delta(measured,base),overall=delta(measured,standard),
                     low=int((status&1!=0).sum()), high=int((status&2!=0).sum()))
                if tuned:
                    observation["per_head"]=group_delta(measured,base)
                    observation["direct"]=direct
                    if POLICY>=16:
                        observation["windows_at"]=spans
                        observation["caps"]=[n for start,n in spans]
                label=order+"_"+tag
                result[label]=observation
                if clock:
                    def main(fn=mac,x=args,b=caps,c=choice):
                        b[8:].copy_(c)
                        fn(x)
                    def all_stages(fn=main,check=guard,end=finish,x=args,r=repair):
                        fn()
                        check(x)
                        end(x)
                        if r is not None:
                            r()
                    calls[label+"_core"]=main
                    calls[label+"_repaired"]=all_stages
                # Keep the executor alive while its weak stage owners are used.
                calls.setdefault("_owners",[]).append(compute)
        if clock:
            owners=calls.pop("_owners")
            result["timing"]=measure(calls)
        print("ORDER",layer,{key:(row["tiles"],round(100*math.sqrt(row["pivot"][0]/row["pivot"][1]),3))
             for key,row in result.items() if key!="timing"})
    finally:
        full._native_kernel=old
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--input",type=Path,default=Path("/states/fast2/live-tensors"))
    cli.add_argument("--out",type=Path,default=Path("observed-panels.json"))
    cli.add_argument("--layers",type=int,nargs="+",default=list(range(144,192)))
    cli.add_argument("--clock",type=int,nargs="*",default=[144,146,148,162,166,191])
    cli.add_argument("--plans",type=int,nargs="+",default=[1,2,3,-2,-4,-8])
    cli.add_argument("--tuned-order",action="store_true",
                     help="Use the selected row layout and return four KV-head error contributions")
    cli.add_argument("--clock-all",action="store_true")
    cli.add_argument("--clamp",action="store_true",help="Truncate every requested budget at COUNT, including the default plan.")
    args=cli.parse_args()
    setup()
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    full.DIRECT_NORMALIZE_MODE="direct"
    kernel=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    records=dict(binary=hashlib.sha256(kernel.blob).hexdigest(),rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in args.layers:
            records["rows"][layer]=run(args.input/f"tail-layer-{layer}.pt",layer,kernel,args.plans,args.clock_all or layer in args.clock,args.tuned_order,args.clamp)
            args.out.write_text(json.dumps(records,allow_nan=False))
