"""Perturb the release time of one K640 pipeline stage at a time, in isolation."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import torch
from probe_history import setup,full,measure,SYMBOL,NATIVE,STEM,SdnnKernel,_mixed_launch
from pv_features import recent_layer

LABELS=("p_dmao","k_ready","k_scale","qk","pv_slot","ew","v","score_reuse")


def trial(index,file,delays,*,matrices=False):
    frame=torch.load(file,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(frame[t].cuda() for t in ("q","k","v","qs","ks"))
    y=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    ctx=k.size(1)
    layer=index%48
    ref=SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin"))
    symbol="p800_mac_stress" if matrices else "p800_credit_probe"
    probe=SdnnKernel(symbol,symbol+".xpubin")
    old=full._native_kernel
    state={}
    def load(name,device):
        if name!=NATIVE: return old(name,device)
        def actual(*args,clusters,cores):
            assert args[12]==0
            state["tmp"]=(args[6],args[7],args[9])
            code=state["code"]
            if code<0:
                ref(*args,clusters=clusters,cores=cores)
            else:
                probe(*args[:12],code,*args[13:],clusters=clusters,cores=cores)
        return _mixed_launch(actual,device,ctx,224)
    full._native_kernel=load
    try:
        task=full.build_compact(q,k,v,qs,ks,y,flags,SYMBOL,certified_v_gain=True,
                             layer=layer,refine_peak=recent_layer(layer,ctx))
    finally:
        full._native_kernel=old
    ready,mac,guard,_,norm=task.stages
    x=ready(prepare=True)
    def invoke(code):
        state["code"]=code
        mac(x)
    invoke(-1)
    cases={"native":-1,"control":0}
    for cycles in delays:
        assert 0<cycles<4096
        for slot,label in enumerate(LABELS):
            cases[f"{label}_{cycles}"]=(slot<<16)|cycles
    if matrices:
        cases={"native":-1,"control":0}
        for c in (1,2,3):
            for label,selector in zip(("qk","s8","fp","pv","combined"),(1,16,4,20,21)):
                cases[f"{label}_{c}"]=c*selector
    magic=0x7fc13579
    for name,value in cases.items():
        for t in state["tmp"]: t.view(torch.int32).fill_(magic)
        y.fill_(float("nan"))
        flags.fill_(-1)
        invoke(value)
        guard(x)
        norm(x)
        arrays=[t.cpu().contiguous().view(torch.int32) for t in (*state["tmp"],flags,y)]
        assert all(not (t==magic).any() for t in arrays[:3])
        if value==-1:
            base=arrays
        assert all(torch.equal(t,u) for t,u in zip(arrays,base)),(index,name)
    timing=measure({n:lambda z=z:invoke(z) for n,z in cases.items()})
    dur=timing["control"]["ms"]
    report={k:round(1000*(v["ms"]-dur),3) for k,v in timing.items()}
    print("CREDIT_TEST",index,dur,report,flush=True)
    return dict(source=hashlib.sha256(ref.blob).hexdigest(),instrumented=hashlib.sha256(probe.blob).hexdigest(),
        bitwise_checked=["num","mass","peak","guard","output_before_fallback"],context=ctx,
        timing=timing,added_us=report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("/input"))
    p.add_argument("--indices",nargs="+",type=int,default=[144,191])
    p.add_argument("--cycles",nargs="+",type=int,default=[256,768,1536])
    p.add_argument("--matrices",action="store_true")
    p.add_argument("--out",type=Path,default=Path("out-credit.json"))
    args=p.parse_args()
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    data={"board":hashlib.sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],"rows":{}}
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.indices:
            data["rows"][i]=trial(i,args.input/f"tail-layer-{i}.pt",args.cycles,matrices=args.matrices)
            args.out.write_text(json.dumps(data,allow_nan=False))
