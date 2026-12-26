"""Timing for the protected 16-bit path with the same exponential-sum guard."""
import argparse
import os
import json
from pathlib import Path
import torch
from graph import HISTORY, Split, read, parts, time_graphs
from trial import diff,check_build


def check(root,names,ctx,repeats):
    x=Split(read(ctx,23))
    x.stage()
    (control,tail),_,_=parts(HISTORY)
    x.call(control)
    x.call(tail)
    ref=x.out.clone()
    assert torch.isfinite(ref).all()
    ops={"frozen":lambda:x.call(control)}
    meta={}
    for name in names:
        assert name.startswith("fp-wide-floatpv") or name.startswith("fp-vendor-wide-floatpv")
        folder=root/name
        check_build(folder)
        (fn,_),_,info=parts(folder/"candidate.so")
        x.call(fn)
        x.call(tail)
        low=x.out.clone()
        info["vs_frozen"]=diff(low,ref)
        assert info["vs_frozen"]<.01
        for i in range(24):
            x.state.fill_(float("nan"))
            x.call(fn)
            x.call(tail)
            assert torch.equal(x.out,low)
        meta[name]=info
        ops[name]=lambda call=fn:x.call(call)
    result=time_graphs(ops,repeats)
    print(ctx,result["median_ms"],[v["vs_frozen"] for v in meta.values()],flush=True)
    return dict(context=ctx,details=meta,**result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("variants",nargs="+")
    p.add_argument("--repeats",type=int,default=19)
    a=p.parse_args()
    rows=[check(a.root,a.variants,ctx,a.repeats) for ctx in (8192,16384,24576,32768)]
    a.out.write_text(json.dumps(dict(gpu=os.environ["PV_GPU"],layer=23,history_only=rows),indent=2))
