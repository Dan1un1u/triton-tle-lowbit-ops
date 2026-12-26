"""Replay a matched FP16 control. Tests history with and without publication barriers."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import torch
from graph import HISTORY, TAIL, native, digest, read, time_graphs, capture_graph
from trial import check_build, diff
from float_path import FloatWorkspace


def test(args,layer,ctx):
    data=read(ctx,layer)
    q,k,v,t,seq,off,ctx,scale=data
    y=torch.empty_like(q.codes,dtype=torch.bfloat16)
    def control():
        assert native.prefill_paged_attention(q,k,v,t,seq,off,y,ctx,scale)
        return y
    ref=control().clone()
    assert torch.isfinite(ref).all()
    h,tail=args.history,args.tail
    assert h.name.startswith("fp-vendor-") and tail.name.endswith("-g0x0")
    other=h.parent/h.name.replace("-vendor-","-")
    builds=[check_build(f) for f in (h,tail,other)]
    a=FloatWorkspace(data,h/"candidate.so",tail/"candidate.so")
    b=FloatWorkspace(data,other/"candidate.so",tail/"candidate.so")
    expected=b.run(y).clone()
    assert torch.isfinite(expected).all()
    oracle=diff(expected,ref)
    assert oracle<.01,(ctx,layer,oracle)
    def tuned():
        return a.run(y)
    assert torch.equal(tuned(),expected)
    g,_=capture_graph(torch.musa,tuned)
    errors=[]
    for i in range(args.stress):
        if i%8==0:
            a.state.fill_(float("nan"))
            y.fill_(float("nan"))
        if i%2:
            g.replay()
        else:
            tuned()
        if not torch.equal(y,expected):
            ix=(y!=expected).nonzero().cpu()
            errors.append(dict(i=i,elements=len(ix),q=int(ix[0,0]),head=int(ix[0,1]),l2=diff(y,expected)))
            print(errors[-1],flush=True)
            if len(errors)>=2:
                break
    if layer==47 and ctx==32768 and args.save:
        args.save.mkdir(parents=True,exist_ok=True)
        torch.save(expected.cpu(),args.save/(h.name+".pt"))
    metrics=time_graphs(dict(frozen=control,fp=tuned,history=lambda:a.launch(0,y),tail=lambda:a.launch(1,y)),args.repeats)
    print(ctx,layer,oracle,i+1,len(errors),metrics["median_ms"],flush=True)
    return dict(layer=layer,context=ctx,algo_l2=oracle,builds=builds,errors=errors,checked=i+1,
                output_sha256=hashlib.sha256(expected.cpu().view(torch.uint8).numpy()).hexdigest(),**metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("history","tail","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--save",type=Path)
    p.add_argument("--cases",default="47x32768,23x8192,23x16384,23x24576,23x32768,0x32768")
    p.add_argument("--stress",type=int,default=64)
    p.add_argument("--repeats",type=int,default=23)
    a=p.parse_args()
    data=dict(gpu=os.environ["PV_GPU"],name=a.history.name,tail=a.tail.name,
              original=[digest(f) for f in (HISTORY,TAIL)],path=digest(Path(__file__).with_name("float_path.py")),cases=[])
    for case in a.cases.split(","):
        data["cases"].append(test(a,*map(int,case.split("x"))))
        a.out.write_text(json.dumps(data,indent=2,allow_nan=False))
    assert not any(row["errors"] for row in data["cases"])
