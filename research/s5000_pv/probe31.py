"""Replay the sealed pair on identical physical KV, without mutating the data."""
import argparse
import ctypes
from pathlib import Path
import hashlib
import json
import os

import torch

from graph import read, time_graphs
import seal
import fp_seal
from float_path import FloatWorkspace
from runtime import Workspace


def verified(data, path):
    fp=path.name.startswith('fp-')
    mod=fp_seal if fp else seal
    spec=mod.verify(path)
    libraries=mod.paths(path,spec) if fp else mod.paths(path)
    opts=[] if fp else [path.name,spec['block'],spec['cols']]
    return (FloatWorkspace if fp else Workspace)(data,*[p/'candidate.so' for p in libraries],*opts)


def describe(ws):
    kernel=ws.parts[0][0]
    resources=(ctypes.c_int*5)()
    assert kernel.flagos_native_resources(resources)==0
    occ=ctypes.c_int()
    assert kernel.flagos_native_occupancy(ctypes.byref(occ))==0
    return dict(resources=list(resources),occupancy=occ.value,
                hashes=[hashlib.sha256(Path(lib._name).read_bytes()).hexdigest() for lib,_ in ws.parts])


def benchmark(paths,ctx,layer,reps):
    d=read(ctx,layer)
    rows={}
    ops={}
    for path in paths:
        ws=verified(d,path)
        y=torch.empty_like(d[0].codes,dtype=torch.bfloat16)
        fp=isinstance(ws,FloatWorkspace)
        name='fp16' if fp else 'fp8'
        assert name not in rows
        rows[name]=describe(ws)
        expected=ws.run(y).clone()
        for _ in range(4):
            ws.run(y)
        torch.musa.synchronize()
        assert torch.equal(y,expected) and torch.isfinite(y).all()
        rows[name]['digest']=hashlib.sha256(y.cpu().view(torch.uint8).numpy()).hexdigest()
        if not reps:
            print('identity',name,rows[name],flush=True)
            continue
        def attach(w,out,key):
            ops[key+'.full']=lambda:w.run(out)
            ops[key+'.pack']=w.stage
            ops[key+'.hist']=lambda:w.launch(0,out)
            ops[key+'.tail']=lambda:w.launch(1,out)
            if hasattr(w,'calibrate'):
                prev=w.meta.clone()
                ops[key+'.cal']=w.calibrate
                ops[key+'.reuse']=lambda:w.run(out,prev)
                assert torch.equal(w.run(out,prev),expected)
        attach(ws,y,name)
    if reps:
        return dict(context=ctx,layer=layer,libraries=rows,**time_graphs(ops,reps,4))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('history',nargs='+',type=Path)
    p.add_argument('--reps',type=int,default=0)
    p.add_argument('--case',action='append')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    results=dict(gpu=os.environ['PV_GPU'],cases=[])
    for case in a.case or ['47x32768']:
        layer,ctx=map(int,case.split('x'))
        run=benchmark(a.history,ctx,layer,a.reps)
        if run:
            results['cases'].append(run)
            print(layer,ctx,run['median_ms'],flush=True)
    if a.out:
        with a.out.open('x') as f:
            json.dump(results,f,allow_nan=False)
