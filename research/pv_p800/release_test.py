"""Return score credits on DMAO. Verify full pre-repair state for every task."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from probe_history import (setup,full,measure,cal,SYMBOL,NATIVE,STEM,
                           SdnnKernel,_mixed_launch)
from pv_features import direct_heads, recent_layer
from compact_live import _select_repairs_vectorized


def check(index,path,kernels):
    ctx=24576 if index<144 else 32768
    layer=index%48
    frame=torch.load(path,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(frame[t].cuda() for t in ("q","k","v","qs","ks"))
    assert k.size(1)==ctx
    y=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    cal.HEAD_ROWS=direct_heads(layer)
    previous=full._native_kernel
    state={}
    def load(name,device):
        if name!=NATIVE:
            return previous(name,device)
        def actual(*args,clusters,cores):
            assert args[12]==0
            state["tmp"]=(args[6],args[7],args[9])
            state["control"]=args[-1]
            state["history"]=args[2]
            if state["which"]=="packed":
                args=(*args[:2],state["prepacked"],*args[3:])
            kernels[state["which"]](*args,clusters=clusters,cores=cores)
        return _mixed_launch(actual,device,ctx,224)
    full._native_kernel=load
    try:
        compute=full.build_compact(q,k,v,qs,ks,y,flags,SYMBOL,layer=layer,
                   certified_v_gain=True,refine_peak=recent_layer(layer,ctx))
    finally:
        full._native_kernel=previous
    ready,mac,guard,_,norm=compute.stages
    x=ready(prepare=True)
    def launch(which):
        state["which"]=which
        mac(x)
    launch("pinned")
    if "packed" in kernels:
        from pack_v_trial import pack
        state["prepacked"],state["conversions"]=pack(state["history"],state["control"],ctx,layer)
    magic=0x7fc13579
    def record(which):
        for t in state["tmp"]:
            t.view(torch.int32).fill_(magic)
        y.view(torch.int16).fill_(0x7f85)
        flags.fill_(-1)
        launch(which)
        guard(x)
        norm(x)
        arrays=[t.cpu().contiguous().view(torch.int32) for t in (*state["tmp"],flags,y)]
        assert all(not (t==magic).any() for t in arrays[:3])
        assert not (arrays[-1].view(torch.int16)==0x7f85).any()
        return arrays
    origin=record("pinned")
    repairs=sum(len(t) for _,t in _select_repairs_vectorized(flags.cpu()))
    control=state["control"].cpu().tolist()[8:]
    def validate(order):
        for name in order:
            for slot,(a,b) in enumerate(zip(record(name),origin)):
                assert torch.equal(a,b),(index,name,slot)
    validate([a for a in kernels if a!="pinned"])
    order=list(kernels)
    shift=layer%len(order)
    clocks=measure({name:lambda tag=name:launch(tag) for name in order[shift:]+order[:shift]})
    validate(reversed(order))
    print("RETIRE",index,control,repairs,{k:round(v["ms"],4) for k,v in clocks.items()},flush=True)
    return dict(repairs=repairs,control=control,timing=clocks,exact_before_after=True,
                preconverted=state.get("conversions"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--arms",nargs="+",default=["pinned","base","fence","deep","deep_fence"])
    p.add_argument("--indices",nargs="+",type=int,default=list(range(96,192)))
    p.add_argument("--out",type=Path,default=Path("retire.json"))
    args=p.parse_args()
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    kernels={n:SdnnKernel(STEM,Path("arms",n+".xpubin")) for n in args.arms}
    hashes={n:sha256(op.blob).hexdigest() for n,op in kernels.items()}
    assert len({op.function.value for op in kernels.values()})>=len(set(hashes.values()))
    data=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
              binaries=hashes,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.indices:
            data["rows"][i]=check(i,args.input/f"tail-layer-{i}.pt",kernels)
            args.out.write_text(json.dumps(data,allow_nan=False))
