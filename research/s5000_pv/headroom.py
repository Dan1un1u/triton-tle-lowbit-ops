"""V scale sweep on captured physical KV. Change only the E4M3 exponent range."""
from pathlib import Path
import os
import hashlib
import json
import argparse

import torch

if __package__:
    from .runtime import Workspace,_page_stats,_affine
else:
    import seal
    import fp_seal
    from graph import read,capture_graph,time_graphs
    from trial import diff
    from float_path import FloatWorkspace
    from runtime import Workspace,_page_stats,_affine


class Scaled(Workspace):
    def calibrate(self):
        assert self.e4 and self.epi
        self.scratch=torch.empty((2,512,128),device=self.q.codes.device,dtype=torch.float32)
        v=self.v
        _page_stats[(4*124,4)](v.codes,v.scales,self.table,self.scratch,
                               v.codes.stride(0),v.scales.stride(0),32,num_warps=4)
        _affine[(512,)](self.scratch,self.meta,254./self.factor,num_warps=1)


def measure(a,layer,ctx,flibs,libs):
    data=read(ctx,layer)
    query,k,v,pt,*_=data
    f=FloatWorkspace(data,*flibs)
    ref=f.run(torch.empty_like(query.codes,dtype=torch.bfloat16)).cpu()
    ids=pt[0,:ctx//64].long().cpu()
    raw=v.codes.cpu().index_select(0,ids).flatten(0,1).float()
    raw*=v.scales.cpu().index_select(0,ids).flatten(0,1).float()[...,None]
    ops={}
    items={}
    for factor in (1,2,4,8,16,32):
        tag=str(factor)
        w=Scaled(data,*libs,a.history.name)
        w.factor=factor
        out=torch.empty_like(query.codes,dtype=torch.bfloat16)
        def full(ws=w,y=out):
            return ws.run(y)
        orig=full().cpu()
        assert torch.isfinite(orig).all()
        c,s=w.meta.cpu().reshape(2,4,128)
        if factor==1:
            center,step=c,s
        assert torch.equal(center,c) and torch.equal(step*factor,s)
        # History reads only full pages below the last query group's start.
        # Terminal partial pages never consumed as FP8 are not counted.
        stop=(ctx-8192+(8191//480)*480)//64*64
        u=(raw[64:stop]-c)/s
        sat=u.abs()>448
        item=dict(l2=diff(orig,ref),over=int(sat.sum()),
                  over_64_256=int(sat[:192].sum()),history_stop=stop,
                  tiny=int((u.abs()<2.**-6).sum()),
                  sha256=hashlib.sha256(orig.view(torch.uint8).numpy()).hexdigest())
        if layer==23 and ctx==32768 and factor==16:
            save=a.output.with_suffix('.tensors')
            save.mkdir(exist_ok=False)
            torch.save(orig,save/(a.history.name+'.pt'))
        g,_=capture_graph(torch.musa,full)
        for i in range(a.stress):
            out.fill_(float('nan'))
            w.state.fill_(i-6.)
            w.meta.fill_(float('nan'))
            g.replay()
            assert torch.equal(orig,out.cpu())
        ops[tag]=full
        items[tag]=item
        print(layer,ctx,tag,item["l2"],item["over"],item["over_64_256"],flush=True)
    return dict(layer=layer,context=ctx,details=items,**time_graphs(ops,a.repeats,4))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("history",type=Path)
    p.add_argument("fp",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--stress",type=int,default=10)
    p.add_argument("--repeats",type=int,default=31)
    a=p.parse_args()
    proof=seal.verify(a.history)
    guard=fp_seal.verify(a.fp)
    libs=[p/"candidate.so" for p in seal.paths(a.history)]
    flibs=[p/"candidate.so" for p in fp_seal.paths(a.fp,guard)]
    out=dict(proof=proof,guard=guard,stress=a.stress,gpu=os.environ['PV_GPU'],cases=[])
    for layer,ctx in [(23,32768),(23,16384),(23,24576),(0,32768),(26,32768),(47,32768)]:
        out["cases"].append(measure(a,layer,ctx,flibs,libs))
        a.output.write_text(json.dumps(out,indent=2,allow_nan=False))
