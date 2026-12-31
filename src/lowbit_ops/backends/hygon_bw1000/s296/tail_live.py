"""Graph-only replacement of the two adjacent Decode expert-tail calls.
The audit graph computes both paths and always returns the original answer.
"""
from pathlib import Path
import json
import torch
from backends.hygon_bw1000 import graph_ffn
from tail_wave import load,launch

shared=graph_ffn.shared
from bridge_check import TAIL_MODE as MODE


class DirectTail:
    def __init__(self, shadow):
        self.fn,self.sha=load()
        proof=json.loads(Path("tail-proof.json").read_bytes())
        assert self.sha==proof["library"] and proof["tree"]==2 and proof["complete"]
        assert proof["math_stress"][str(MODE)]["changed"]==[0]*4
        assert proof["activation"]["results"][str(MODE-24)]["count"]==0
        self.tree=proof["tree"]
        self.pending=None
        self.calls=0
        self.shadow=shadow
        if shadow:
            self.pointer=torch.zeros(1,dtype=torch.int64,device="cuda")
            self.steps=torch.zeros_like(self.pointer)
            self.counts=torch.empty((6096,6),device="cuda",dtype=torch.int64)
            self.errors=torch.empty((6096,6),device="cuda",dtype=torch.float64)
        self.old_activate=shared.swiglu_int8
        self.old_down=graph_ffn.down_and_combine
        shared.swiglu_int8=self.activate
        graph_ffn.down_and_combine=self.down

    def active(self):
        return shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()

    def activate(self,x,*args,**kwargs):
        if not self.active() or x.shape!=(8,1536):
            return self.old_activate(x,*args,**kwargs)
        assert self.pending is None and not args and not kwargs
        c,s=self.old_activate(x) if self.shadow else (x,None)
        self.pending=(x,c,s)
        return c,s

    def down(self,c,w,s,ws,ids,prob,**options):
        if not self.active():
            return self.old_down(c,w,s,ws,ids,prob,**options)
        x,code,scale=self.pending
        self.pending=None
        assert code is c and s is scale
        assert (options["tile_n"],options["tile_k"],options["warps"])==(4,64,4)
        data=(x,w,ws,ids,prob,options["factor"])
        self.calls+=1
        y=launch(self.fn,data,MODE,self.tree)
        if not self.shadow:
            return y
        original=self.old_down(c,w,s,ws,ids,prob,**options)
        diagnostic=launch(self.fn,data,MODE,self.tree,True)
        pairs=((y,original),(diagnostic[1],c),(diagnostic[2],s))
        stat=torch.stack([torch.count_nonzero(u!=v) for u,v in pairs]+[
            torch.count_nonzero(diagnostic[0]!=y),torch.count_nonzero(~torch.isfinite(y)),
            torch.count_nonzero(~torch.isfinite(diagnostic[2]))])
        norm=torch.stack([t for u,v in pairs for t in
                         ((u.float()-v.float()).square().sum(),v.float().square().sum())]).double()
        self.counts.index_copy_(0,self.pointer,stat[None,:])
        self.errors.index_copy_(0,self.pointer,norm[None,:])
        self.pointer.add_(1).remainder_(6096)
        self.steps.add_(1)
        return original

    def start(self):
        assert self.calls==48 and self.pending is None
        if self.shadow:
            self.pointer.zero_()
            self.steps.zero_()

    def stamp(self):
        return dict(shadow=self.shadow,library=self.sha,mode=MODE,tree=self.tree,calls=self.calls)

    def proof(self):
        assert self.shadow and self.steps.item()==6096 and self.pointer.item()==0
        diff=self.counts.sum(0).tolist()
        assert torch.isfinite(self.errors).all()
        a,b=self.errors.view(6096,3,2).unbind(-1)
        error=(a/b.clamp_min(1.e-24)).sqrt()
        worst=error.max(0)
        by_layer=(self.counts[:,:3]!=0).view(127,48,3).sum(0).tolist()
        return dict(**self.stamp(),rows=self.steps.item(),changes=diff,
                    rows_by_layer=by_layer,verified=not any(diff),
                    l2=(a.sum(0)/b.sum(0).clamp_min(1.e-24)).sqrt().tolist(),
                    worst_l2=worst.values.tolist(),worst_layer=(worst.indices%48).tolist())
