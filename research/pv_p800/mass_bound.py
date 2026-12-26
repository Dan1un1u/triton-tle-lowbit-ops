"""P800 bound on removing the 129th column. Never an attention result.

The 128-column versions compute the numerator alone. Return one copy of
the first numerator lane in place of the denominator to keep output DMA.
The tight arm additionally prepares V at width 128 outside the timed region.
Only run in a separate laboratory staging directory, never in vLLM.
"""
import argparse
from pathlib import Path


def generate(staged):
    src=(staged/"p800_history_640_depth3.xpu").read_text()
    pipe=(staged/"p800_pv_pipeline.hpp").read_text()
    c=(staged/"p800_pv_config.hpp").read_text()
    for tag,num in [("LOCAL",0),("BURST",3),("GROUPED",0),("POLICY",29)]:
        assert f"#define PV_{tag} {num}\n" in c
    include='#include "p800_pv_pipeline.hpp"'
    assert src.count(include)==2
    src=src.replace(include,pipe)
    cfg="__builtin_xpu_mm_cfg_int(64,live,129,0);"
    mass="mdst,output_scratch+width*rows*sizeof(float),sizeof(float),3"
    assert src.count(cfg)==10 and src.count(mass)==2
    src=src.replace(cfg,cfg.replace("129","128")).replace(mass,"mdst,output_scratch,sizeof(float),3")
    (staged/"width_pitch.xpu").write_text(src)
    assert src.count("constexpr int pv_width=160;")==2
    (staged/"width_tight.xpu").write_text(src.replace("constexpr int pv_width=160;","constexpr int pv_width=128;"))


def run(args):
    from hashlib import sha256
    import os
    import json
    import torch
    import release_test as core

    core.setup()
    core.full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    kernels={n:core.SdnnKernel(core.STEM,Path("arms",n+".xpubin")) for n in args.arms}
    hashes={n:sha256(op.blob).hexdigest() for n,op in kernels.items()}
    assert len({op.function.value for op in kernels.values()})==len(set(hashes.values()))==len(hashes)
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                binaries=hashes,rows={},scope="numerator bound, mass lane invalid")
    assert "pinned" in kernels
    def check(index):
        f=torch.load(args.input/f"tail-layer-{index}.pt",map_location="cpu",weights_only=True)
        q,k,v,qs,ks=(f[t].cuda() for t in ("q","k","v","qs","ks"))
        ctx=k.size(1)
        layer=index%48
        core.cal.HEAD_ROWS=core.direct_heads(layer)
        y=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
        flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
        prev=core.full._native_kernel
        state={}
        def load(name,device):
            if name!=core.NATIVE:
                return prev(name,device)
            def actual(*a,clusters,cores):
                assert len(a)==21 and a[12]==0 and a[-3]==ctx
                state["tmp"]=(a[6],a[7],a[9])
                state["ctrl"]=a[-1]
                key=state["key"]
                if key=="tight":
                    a=(*a[:2],state["history"],*a[3:-2],state["causal"],a[-1])
                elif key=="pinned":
                    state["wide"]=(a[2],a[-2])
                kernels[key](*a,clusters=clusters,cores=cores)
            return core._mixed_launch(actual,device,ctx,224)
        core.full._native_kernel=load
        try:
            compute=core.full.build_compact(q,k,v,qs,ks,y,flags,core.SYMBOL,layer=layer,
                        certified_v_gain=True,refine_peak=core.recent_layer(layer,ctx))
        finally:
            core.full._native_kernel=prev
        ready,mac,*_=compute.stages
        x=ready(prepare=True)
        def launch(key):
            state["key"]=key
            mac(x)
        launch("pinned")
        for key,t in zip(("history","causal"),state["wide"]):
            assert t.is_contiguous() and t.element_size()==2, (key,t.shape,t.dtype)
            state[key]=t.view(-1,160)[:,:128].contiguous()
        def record(key):
            for t in state["tmp"]:
                t.view(torch.int32).fill_(0x7fc13579)
            launch(key)
            a,m,b=(t.cpu().contiguous() for t in state["tmp"])
            for t in (a,b,m):
                assert not (t.view(torch.int32)==0x7fc13579).any()
            if key!="pinned":
                assert torch.equal(m.view(-1).view(torch.int32),a.view(-1,128)[:,0].view(torch.int32))
            return a.view(torch.int32),b.view(torch.int32)
        ref=record("pinned")
        def validate(order):
            for key in order:
                z=record(key)
                for part,(a,b) in enumerate(zip(ref,z)):
                    if not torch.equal(a,b):
                        raise AssertionError((index,key,part,int((a!=b).sum())))
        validate(kernels)
        clocks=core.measure({n:lambda tag=n:launch(tag) for n in kernels})
        validate(reversed(kernels))
        print("WIDTH",index,{n:round(v["ms"],5) for n,v in clocks.items()},flush=True)
        return dict(timing=clocks,exact_numerator_and_peak=True,control=state["ctrl"].cpu().tolist()[8:])
    with torch.cuda.stream(torch.cuda.Stream()):
        for index in args.indices:
            result["rows"][index]=check(index)
            args.out.write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate",type=Path)
    p.add_argument("--input",type=Path)
    p.add_argument("--out",type=Path,default=Path("width.json"))
    p.add_argument("--indices",type=int,nargs="+",default=[144,147,166,191,96,99,118,143])
    p.add_argument("--arms",nargs="+",choices=("pinned","pitch","tight"),default=["pinned","pitch","tight"])
    args=p.parse_args()
    if args.generate:
        generate(args.generate)
    else:
        run(args)
