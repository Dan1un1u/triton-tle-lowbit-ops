"""Short-prefill diagnostics. Graphs share original storage and inputs."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import inspect


def cells(func):
    """Read the populated closure slots. Optional paired-head plans can be unbound."""
    values={}
    for key,entry in zip(func.__code__.co_freevars,func.__closure__ or ()):
        try:
            values[key]=entry.cell_contents
        except ValueError:
            continue
    return values

import json
import os

import torch
from boundary import prepare, capture, configure
from block_times import replay
import cohort_plan_position64 as cal


def probe(ctx):
    graphs,check,held,_,verify,meta=prepare(ctx,0)
    base=graphs["custom"]
    assert meta["repairs"]==0
    core=base.known["launch"]
    ready,matmul,flags,_,norm=core.stages
    inp=ready()
    make=cells(ready)["make"]
    env=inspect.getclosurevars(make.calibrate).nonlocals
    anchor=cells(make)
    def tensors():
        return tuple(x.clone() for x in (env["maxima"],env["masses"],*ready(),make.forward))
    make.calibrate()
    refs=tensors()
    def same():
        return [int((a!=b).sum().item()) for a,b in zip(tensors(),refs)]
    cost={"base":base,"vendor":graphs["fp16"],"page":base.pages,"work":base.attention,
          "prepare":capture(lambda:ready(True)), "calibrate":capture(make.calibrate),
          "stage":capture(ready),"main":capture(lambda:matmul(inp)),
          "flags":capture(lambda:flags(inp)),"normalize":capture(lambda:norm(inp))}
    times=replay(cost)
    base.with_host()
    check()
    source=(env["source_q"],env["source_s"],env["sample_k"],env["sample_ks"],
            env["lut"],env["maxima"],env["masses"])
    mask,lane,visible=env["extra"]
    assert lane==3 and visible==int(ctx==8192)
    program=env["program"]
    trials={}
    def run(lanes):
        program(*source,mask,lanes,visible,clusters=4*lanes,cores=8)
    for n in (3,6,12,24,48,1,2,4,8,16,32):
        env["maxima"].fill_(float("nan"))
        if ctx==8192:
            env["masses"].fill_(float("nan"))
        run(n)
        assert torch.equal(env["maxima"],refs[0]) and torch.equal(env["masses"],refs[1]),(ctx,n)
        trials[str(n)]=capture(lambda:run(n))
    sweep=replay(trials)
    ab={}
    if Path("px_sample_pipe.xpubin").exists():
        from launch_sdnn import SdnnKernel
        assert not anchor["direct_query"]
        pipe=SdnnKernel("px_sample_pipe","px_sample_pipe.xpubin")
        for lanes in (3,6,12):
            env["maxima"].fill_(float("nan"))
            if ctx==8192:
                env["masses"].fill_(float("nan"))
            call=lambda n=lanes:pipe(*source,mask,n,visible,0,int(ctx==16384),clusters=4*n,cores=8)
            call()
            fail=[int((env[k]!=refs[i]).sum()) for i,k in enumerate(("maxima","masses"))]
            print("PX_SAMPLE_DIFFERENCES",ctx,lanes,fail,flush=True)
            assert fail==[0,0]
            ab[f"pipe_{lanes}"]=capture(call)
        if cells(anchor["query_rows"])["use_token_major"]:
            q=anchor["query_rows"](anchor["q"])
            assert q.is_contiguous()
            for n in (3,6):
                direct=lambda n=n:pipe(q,*source[1:],mask,n,visible,1,int(ctx==16384),clusters=4*n,cores=8)
                env["maxima"].fill_(float("nan"))
                direct()
                assert torch.equal(env["maxima"],refs[0]) and torch.equal(env["masses"],refs[1]),n
                ab[f"direct_{n}"]=capture(direct)
        ab["original"]=cost["calibrate"]
        for label,g in ab.items():
            g.replay()
            assert torch.equal(env["maxima"],refs[0]) and torch.equal(env["masses"],refs[1]),label
        ab=replay(ab)
        print("SHORT_PIPE_US",{k:round(v["ms"]*1000,1) for k,v in ab.items()},flush=True)
    for tag,g in trials.items():
        g.replay()
        assert torch.equal(env["maxima"],refs[0]) and torch.equal(env["masses"],refs[1]),tag
    assert not any(same())
    base.with_host()
    check()
    print("SHORT_COST_US",ctx,{k:round(v["ms"]*1000,1) for k,v in times.items()},flush=True)
    print("SHORT_LANES_US",ctx,{k:round(v["ms"]*1000,1) for k,v in sweep.items()},flush=True)
    return dict(times=times,lanes=sweep,pipeline=ab,exact=True,flags=meta["repairs"],
                visible=visible,raw_shape=list(env["source_q"].shape),direct=anchor["direct_query"])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                binary=sha256(Path("p800_critical_early_kv.xpubin").read_bytes()).hexdigest(),report={})
    worker=configure()
    with torch.cuda.stream(torch.cuda.Stream()):
        for c in (8192,16384):
            result["report"][c]=probe(c)
            args.output.write_text(json.dumps(result,allow_nan=False)+"\n")
