"""Long, unscored R44 stress including the optional double-buffer ablation.

The ring alternates the three implementations, in graph and direct calls,
against an explicit consumer barrier. Check the full output after every call
and both ends of all writable run buffers. Not a timing benchmark.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import torch

from graph import capture_graph, digest, read
from trial import check_build
from stress import guarded_tensor
from runtime import Workspace
from float_path import FloatWorkspace
from headroom import Scaled
from v_policy import ZeroCenter, WIDE
import seal
import fp_seal


def setup(root,data,layer,ctx):
    full=root.name.startswith("fp-")
    spec=(fp_seal if full else seal).verify(root)
    h,t=fp_seal.paths(root,spec) if full else seal.paths(root)
    alternate=h.with_name(h.name.replace("-vendor-","-"))
    assert h!=alternate and check_build(alternate)
    q=data[0].codes
    def create(folder):
        lib=[p/"candidate.so" for p in (folder,t)]
        if full:
            return FloatWorkspace(data,*lib)
        impl=ZeroCenter if layer==0 else Scaled if layer in WIDE else Workspace
        w=impl(data,*lib,spec["variant"],spec["block"],spec["cols"])
        if layer in WIDE:
            w.factor=16
        return w
    direct=create(alternate)
    target=torch.empty_like(q,dtype=torch.bfloat16)
    direct.run(target)
    ref=target.clone()
    assert torch.isfinite(ref).all()
    w=create(root)
    sides=[]
    for name in ("key","value","linear","scales","lse","state")+(("hist",) if not full else ()):
        x=getattr(w,name)
        v=guarded_tensor(x,sides)
        if name=="linear":
            v.copy_(x)
        setattr(w,name,v)
    if full:
        w.hist=w.value
    else:
        w.meta=w.scales[(ctx//64)*256:]
    out=guarded_tensor(target,sides)
    cached=None
    if not full and ctx>16384:
        w.calibrate()
        cached=w.meta.clone()
    def call():
        return w.run(out) if full else w.run(out,cached)
    call()
    assert torch.equal(ref,out)
    graph,_=capture_graph(torch.musa,call)
    def check():
        assert torch.equal(ref,out),(h.name,layer,ctx)
    def clean():
        assert torch.stack([(x==33).all() for x in sides]).all(),(h.name,layer,ctx)
    def run(i):
        if i%8 in (0,1):
            out.fill_(float("nan"))
            w.state.fill_(float("nan"))
            w.scales.fill_(float("nan"))
            w.key.fill_(i%127)
            w.value.fill_(float("nan"))
            if not full:
                w.hist.fill_((i%191)-95)
        if i%2:
            graph.replay()
        else:
            call()
        check()
        if i%64==63:
            clean()
    report=dict(hashes=[digest(p/"candidate.so") for p in (root,t,alternate)],guard_count=len(sides),
                reference_sha256=hashlib.sha256(ref.cpu().view(torch.uint8).numpy()).hexdigest())
    return run,clean,report


def exercise(a,layer,ctx):
    data=read(ctx,layer)
    arms={k:setup(path,data,layer,ctx) for k,path in
          (("triple",a.triple),("double",a.double),("matched",a.matched))}
    assert arms["triple"][2]["reference_sha256"]==arms["double"][2]["reference_sha256"]
    order=list(arms)
    for i in range(a.count):
        start=(i//2)%3
        rotated=order[start:]+order[:start]
        for key in (rotated if i%2==0 else rotated[::-1]):
            arms[key][0](i)
        if i%256==255:
            print(layer,ctx,i+1,flush=True)
    for _,clean,_ in arms.values():
        clean()
    return dict(layer=layer,context=ctx,per_arm=a.count,arms={k:v[-1] for k,v in arms.items()})


def main():
    p=argparse.ArgumentParser()
    for key in ("triple","double","matched","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--count",type=int,default=1024)
    a=p.parse_args()
    assert __debug__ and a.count>0 and a.count%2==0
    cases=[(23,16384),(23,24576),(23,32768),(0,32768),(47,32768),(26,24576)]
    result=dict(board=os.environ["PV_GPU"],calls=3*len(cases)*a.count,
                rows=[exercise(a,l,t) for l,t in cases])
    with a.out.open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)


if __name__=="__main__":
    main()
