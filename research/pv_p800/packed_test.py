"""Compare device-side V staging with repeated DMAI across every K640 launch.

The supplied context and mathematical contract must match. Charge preparation,
including one additional launch, and report the optimistic zero-cost variant.
Only test in a diagnostic directory. No non-standard pointer reaches vLLM.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from probe_history import setup, full, measure, SYMBOL, NATIVE, STEM, SdnnKernel, _mixed_launch
from pv_features import COUNT, POLICY, layer_budget, recent_layer


def run(path,idx,kernels,stage,budget):
    data=torch.load(path,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(data[n].cuda() for n in ("q","k","v","qs","ks"))
    ctx=k.shape[1]
    out=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    info={}
    packet=torch.empty((32+4*COUNT*640*160//4,),device=q.device,dtype=torch.float32)

    def replace(*args,clusters,cores):
        info["input"]=args[2]
        info["config"]=args[-1]
        info["num"]=args[6]
        info["mass"]=args[7]
        info["peak"]=args[9]
        if info["packed"]:
            args=(*args[:-1],packet)
        kernels[info["packed"]](*args,clusters=clusters,cores=cores)

    old=full._native_kernel
    wrapped=_mixed_launch(replace,q.device,ctx,224)
    full._native_kernel=lambda op,d: wrapped if op==NATIVE else old(op,d)
    try:
        work=full.build_compact(q,k,v,qs,ks,out,flags,SYMBOL,certified_v_gain=True,
                                layer=idx%48,refine_peak=recent_layer(idx%48,ctx))
    finally:
        full._native_kernel=old
    ready,main,guard,_,finish=work.stages
    args=ready(prepare=True)
    def launch(packed):
        info["packed"]=packed
        main(args)
    launch(False)
    original,settings=info["input"],info["config"]
    assert len(settings)==12
    if budget is not None:
        assert 0<=budget<=COUNT
        settings[8:].fill_(float(budget))
    limits=[min(int(x),COUNT) for x in settings[8:].cpu()]
    def prep():
        stage(original,settings,packet,ctx,COUNT,clusters=4*COUNT,cores=8)
    def prepared():
        prep()
        launch(True)
    prep()
    assert torch.equal(settings.cpu(),packet[:12].cpu())
    values=packet[32:].view(torch.int8).view(4,COUNT*640,160)
    code=values.cpu()
    for h,n in enumerate(limits):
        if not n:
            continue
        assert original.shape==(4,ctx,160)
        expect=(original[h,640:640*(n+1),:129].cpu().float()*settings[h+4].item()).round().clamp(-128,127).to(torch.int8)
        got=code[h,:n*640,:129]
        assert torch.equal(got,expect),(h,int(got.ne(expect).sum()),got.abs().max())
    observed={}
    for packed in (False,True):
        for key in ("num","mass","peak"):
            info[key].fill_(float("nan"))
        out.fill_(float("nan"))
        flags.fill_(-1)
        launch(packed)
        guard(args)
        finish(args)
        current={key:info[key].cpu() for key in ("num","mass","peak")}
        current.update(output=out.cpu(),guard=flags.cpu())
        assert all(torch.isfinite(x).all() for x in current.values())
        if not packed:
            base=current
        else:
            observed={k:int(v.ne(base[k]).sum()) for k,v in current.items()}
            assert sum(observed.values())==0,observed
    elapsed=measure(dict(original=lambda:launch(False),ready=lambda:launch(True),prep=prep,combined=prepared))
    print("TIMING",idx,budget,limits,{k:round(x["ms"],4) for k,x in elapsed.items()})
    # 224 pairs + 64 singles / 4 heads, each of these prefix panels is
    # processed one time per task. Payload counts, not HBM measured bytes.
    saved=sum(limits)*640*160*72
    prep_bytes=sum(limits)*640*160*3
    return dict(caps=limits,context=ctx,issued_read_reduction=saved,issued_setup_bytes=prep_bytes,
                changed=observed,ms=elapsed)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("/states/fast2/live-tensors"))
    p.add_argument("--layers",type=int,nargs="+",default=[96,143,144,191])
    args=p.parse_args()
    assert COUNT==16 and POLICY
    setup()
    standard=SdnnKernel(STEM,Path("long_variant",STEM+".xpubin"))
    packet=SdnnKernel(STEM,"packed.xpubin")
    stage=SdnnKernel("pv_stage_v","pv_stage_v.xpubin")
    assert packet.function.value!=standard.function.value
    report=dict(sha={k:hashlib.sha256(v.blob).hexdigest() for k,v in
                     (("original",standard),("packet",packet),("prep",stage))},layers={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in args.layers:
            for n in (None,2,4,8,16):
                row=run(args.input/f"tail-layer-{idx}.pt",idx,(standard,packet),stage,n)
                report["layers"][f"{idx}-{n}"]=row
                Path("packing.json").write_text(json.dumps(report,allow_nan=False))
