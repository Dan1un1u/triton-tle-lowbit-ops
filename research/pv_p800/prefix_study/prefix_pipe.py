"""Measure an exact 64-key sampler within the complete prefix, not an isolated DMA."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import os
import json
import torch
from boundary import capture,configure,prepare
import cohort_plan_position64 as cal
from launch_sdnn import SdnnKernel
from block_times import replay
import compact_full as full


def probe(n):
    kernel=SdnnKernel("px_sample_pipe","px_sample_pipe.xpubin")
    tasks={}
    results={}
    states={}
    coverage={}
    held=[]
    old=cal.sampled_causal_calibration,cal.peak_only_calibration,cal.direct_query_calibration
    orig=cal.DIRECT_QUERY_CONTEXTS
    peak=n==16384
    def restore():
        cal.sampled_causal_calibration,cal.peak_only_calibration,cal.direct_query_calibration=old
        cal.DIRECT_QUERY_CONTEXTS=orig
    try:
        for mode in ("base","pipe","direct"):
            restore()
            stats=[0]
            if mode!="base":
                direct=mode=="direct"
                def program(*args,ct=stats,tok=direct,**kwargs):
                    ct[0]+=1
                    return kernel(*args,int(tok),int(peak),**kwargs)
                def setup(device,count,load_binary=True):
                    return program,old[0](device,count,load_binary=False)[1]
                cal.sampled_causal_calibration=setup
                cal.peak_only_calibration=setup
                if direct:
                    cal.direct_query_calibration=lambda is_peak:program
                    cal.DIRECT_QUERY_CONTEXTS=(n,)
            graphs,check,keep,extra,_,meta=prepare(n,0)
            current=graphs["custom"]
            if mode=="base":
                ref=keep[-1].clone()
                flags=current.known["decision"].clone()
                refs=[v.clone() for v in current.known["launch"].stages[0](True)]
                tasks["fp16"]=graphs["fp16"]
            assert meta["repairs"]==0
            ready=current.known["launch"].stages[0]
            packet=ready(True)
            assert all(torch.equal(l,r) for l,r in zip(refs,packet))
            assert torch.equal(ref,keep[-1]) and torch.equal(flags,current.known["decision"])
            tasks[mode]=current
            tasks[mode+"_ready"]=capture(lambda:ready(True))
            current.with_host()
            check()
            assert stats[0]>0 if mode!="base" else stats[0]==0
            coverage[mode]=stats[0]
            held.append((current,check,keep,extra,kernel))
        results=replay(tasks)
        for current,check,keep,extra,kernel in held:
            current.with_host()
            check()
            assert torch.equal(ref,keep[-1])
        print("PX_JOIN_US",n,{k:round(t["ms"]*1000,1) for k,t in results.items()},flush=True)
        return dict(timing=results,calibration_calls=coverage,exact=True,repairs=0)
    finally:
        restore()


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             sample=sha256(Path("px_sample_pipe.xpubin").read_bytes()).hexdigest(),blocks={})
    worker=configure()
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (8192,16384):
            doc["blocks"][n]=probe(n)
            args.output.write_text(json.dumps(doc,allow_nan=False)+"\n")
