"""Screen MP31 history changes on the identical projected replay.
Invalid arithmetic probes are kept off the serving entry and out of speed claims.
"""
import argparse
from pathlib import Path
import os
import json
import hashlib
import math

import torch

from graph import capture_graph, read, time_graphs
from probe31 import describe, verified
from trial import check_build
from runtime import Workspace


def case(a,layer,ctx):
    d=read(ctx,layer)
    baseline=verified(d,a.base)
    assert baseline.block==16 and baseline.cols==128
    y=torch.empty_like(d[0].codes,dtype=torch.bfloat16)
    ref=baseline.run(y).clone()
    assert torch.isfinite(ref).all()
    rows,ops={},{}
    for f in [a.base]+[a.base.parent/x for x in a.others]:
        name=f.name
        if "v1" in name.split("-") or any(x.startswith("whole") for x in name.split("-")):
            raise ValueError("unstable or incompatible trial")
        diag=any(flag.startswith("diag") for flag in name.split("-"))
        assert diag==a.diagnostic or f==a.base
        tail=a.tail
        if a.bridge:
            from bridge import MODES
            for k in name.split('-'):
                if k in MODES:
                    tail=f.parent/(MODES[k]+'-g1x0')
        if f==a.base:
            ws=baseline
        else:
            check_build(f)
            check_build(tail)
            ws=Workspace(d,f/"candidate.so",tail/"candidate.so",name,baseline.block,baseline.cols)
        item=rows[name]=describe(ws)
        out=torch.empty_like(y)
        def step(w=ws,z=out):
            return w.run(z)
        print('launch', name,flush=True)
        first=step().clone()
        if not diag:
            item['sha256']=hashlib.sha256(first.cpu().view(torch.uint8).numpy()).hexdigest()
            item['rel_l2']=float(torch.linalg.vector_norm((first.float()-ref.float()))/
                                  torch.linalg.vector_norm(ref.float()))
            item['diff']=int((first!=ref).sum())
            g,_=capture_graph(torch.musa,step)
            unstable=[]
            for i in range(a.checks):
                if i%4==0:
                    ws.state.fill_(float('nan'))
                    out.fill_(float('nan'))
                if i%2:
                    step()
                else:
                    g.replay()
                cnt=int((out!=first).sum())
                if cnt:
                    unstable.append(cnt)
            item['unstable']=unstable
            if unstable or not math.isfinite(item['rel_l2']):
                print("unstable",name,unstable[:6],flush=True)
                continue
        key='a' if f==a.base else name
        ops[key]=lambda w=ws,z=out:w.launch(0,z)
        if not diag and not a.diagnostic:
            ops[key+".full"]=step
    assert 'a' in ops
    times=time_graphs(ops,a.repeats,5)
    for k,v in times['median_ms'].items():
        info=rows.get(k,rows[a.base.name])
        if not k.endswith('.full'):
            print(k.replace(a.base.name.split('-epi-')[0],''),info['resources'][:2],
                  info['occupancy'],info.get('diff'),round(v,4),round(times['median_ms'].get(k+'.full',0),4),flush=True)
    return dict(layer=layer,ctx=ctx,rows=rows,**times)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('tail',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('others',nargs='+')
    p.add_argument('--case',action='append')
    p.add_argument('--checks',type=int,default=24)
    p.add_argument('--repeats',type=int,default=37)
    p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--bridge',action='store_true')
    a=p.parse_args()
    result=dict(card=os.environ['PV_GPU'],base=a.base.name,diagnostic=a.diagnostic,checks=a.checks,cases=[])
    for shape in a.case or ['47x32768']:
        result['cases'].append(case(a,*map(int,shape.split('x'))))
    with a.output.open('x') as f:
        json.dump(result,f,allow_nan=False)
