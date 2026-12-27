"""Check each real physical byte of the written heads, then use paired graphs."""
import argparse
import ctypes
import json
import os
from pathlib import Path

import torch
from graph import read, time_graphs, capture_graph, B
from ingress import digest
from backends.mthreads_s5000 import native_qkv_writeback as native

FROZEN=B/"native_qkv_writeback_v_page_tile_key_order.so"


def load(path):
    lib=ctypes.CDLL(str(path))
    fn=lib.flagos_qk_writeback
    original=native._entry(True,False,True)
    fn.argtypes=original.argtypes
    fn.restype=original.restype
    if hasattr(lib,'resources'):
        vals=(ctypes.c_int*9)()
        assert lib.resources(vals)==0
        res=list(vals)
    else:
        res=None
    return fn,res


def attach(data,h,fn):
    q,k,v,table,_,_,ctx,scale=data
    device=q.codes.device
    pos=torch.arange(ctx-8192,ctx,device=device,dtype=torch.long)
    slot=table[0].index_select(0,pos//64).long()*64+pos%64
    inputs=[h[key].to(device) for key in ('qkv','q_weight','k_weight','positions','cos_sin_cache')]+[slot]
    assert inputs[0].is_contiguous() and inputs[0].shape==(8192,5120)
    assert k.codes.stride()[1:]==(128,8192,1) and v.codes.stride()[1:]==(1,8192,64)
    outs=[z for t in (q,k,v) for z in (t.codes,t.scales)]
    args=[a.data_ptr() for a in inputs+outs]+[
        8192,5120,k.codes.size(0)*64,k.codes.stride(0),k.scales.stride(0),
        v.codes.stride(0),v.scales.stride(0),h["eps"]]
    def step():
        assert inputs
        rc=fn(*args,torch.musa.current_stream().musa_stream)
        if rc:
            raise ValueError(rc)
    return step


def screen(a,layer,ctx):
    data=read(ctx,layer)
    q,k,v,table,*_=data
    h=torch.load(f"/fixtures/prefill-kv{ctx}-layer{layer}.pt",weights_only=True,map_location='cpu')
    touched=table[0,ctx//64-128:ctx//64].long()
    assert len(touched.unique())==128
    expected=[z.clone() for t in (q,k,v) for z in (t.codes,t.scales)]
    outputs=[z for t in (q,k,v) for z in (t.codes,t.scales)]
    ops={}
    cases={}
    original=digest(FROZEN.read_bytes())
    for name in ['frozen']+a.variants:
        f=a.directory/name
        so=FROZEN if name=='frozen' else f/'writer.so'
        sha=digest(so.read_bytes())
        if name!='frozen':
            m=json.loads((f/'build.json').read_text())
            assert sha==m['writer'] and m['source']==digest((f/'writeback.mu').read_bytes())
        if name=='plain':
            assert sha==original
        fn,res=load(so)
        step=attach(data,h,fn)
        step()
        graph,_=capture_graph(torch.musa,step)
        errs=[]
        for i in range(a.checks):
            for j,z in enumerate(outputs):
                val=-128 if j%2==0 else -1.
                if j<2:
                    z.fill_(val)
                else:
                    z.index_fill_(0,touched,val)
            (step if i%2 else graph.replay)()
            torch.musa.synchronize()
            count=[0 if torch.equal(x,y) else int((x!=y).sum()) for x,y in zip(outputs,expected)]
            if any(count):
                errs.append(count)
                break
        cases[name]=dict(sha=sha,resources=res,mismatch=errs)
        print(layer,ctx,name,res,errs,flush=True)
        if not errs:
            ops[name]=step
    assert 'frozen' in ops
    t=time_graphs(ops,a.repeats,5)
    print("medians, us", {k:round(x*1000,1) for k,x in t['median_ms'].items()},flush=True)
    return dict(layer=layer,context=ctx,cases=cases,**t)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("variants",nargs='+')
    p.add_argument("--case",action="append")
    p.add_argument("--checks",type=int,default=3)
    p.add_argument("--repeats",type=int,default=73)
    a=p.parse_args()
    result=dict(gpu=os.environ['PV_GPU'],checks=a.checks,cases=[])
    for spec in a.case or ['47x32768','26x16384']:
        result['cases'].append(screen(a,*map(int,spec.split("x"))))
    with a.out.open("x") as f:
        json.dump(result,f,allow_nan=False)
