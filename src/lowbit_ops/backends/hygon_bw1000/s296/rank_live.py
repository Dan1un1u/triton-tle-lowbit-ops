"""Explicit Decode graph hand-off from router logits to one fused Gate launch.

Only active during single-token graph capture. In shadow mode the ordinary
router produces the live outputs and we compare both ranking and projection.
No device-to-host synchronization is performed inside the captured path.
"""
import torch
from panel_contract import RANK_MODES
from rank_gate_replay import prepare, fused


class Ranked:
    def __init__(self,mode,library,shadow):
        self.mode=mode
        self.shadow=shadow
        self.symbol=dict(sha256=library,mode=mode,symbol="rank_wave_mv")
        self.joint=prepare()
        self.pending=None
        self.count=0
        if shadow:
            self.pos=torch.zeros(1,dtype=torch.int64,device="cuda")
            self.seen=torch.zeros_like(self.pos)
            self.logs=torch.empty((48*127,4),device="cuda")

    def produce(self,x,weights,ids):
        assert self.pending is None and weights.is_contiguous() and ids.is_contiguous()
        assert x.shape==(1,128) and weights.shape==ids.shape==(1,8)
        self.pending=(x,weights,ids)

    def consume(self,x,w,xs,ws,ids,out):
        assert self.pending is not None
        logits,prior,targets=self.pending
        self.pending=None
        assert targets.data_ptr()==ids.data_ptr() and ids.shape==(8,) and ids.dtype==torch.int32
        i=torch.empty_like(ids) if self.shadow else ids
        prob=torch.empty_like(prior) if self.shadow else prior
        fused(self.joint,RANK_MODES[self.mode],x,w,xs,ws,logits,i,prob,out)
        self.count+=1
        if self.shadow:
            diff=prob-prior
            row=torch.stack(((i!=ids).sum().float(),diff.square().sum(),
                             prior.square().sum(),(diff!=0).sum().float()))
            self.logs.index_copy_(0,self.pos,row.view(1,4))
            self.seen.add_(1)
            self.pos.add_(1).remainder_(len(self.logs))

    def begin(self):
        assert self.pending is None and self.count==48
        if self.shadow:
            self.pos.zero_()
            self.seen.zero_()

    def verify(self):
        assert self.shadow and self.seen.item()==6096 and self.pos.item()==0
        bad,error,norm,changed=self.logs.T
        relative=(error/norm.clamp_min(1e-20)).sqrt()
        assert torch.isfinite(relative).all() and (norm>0).all()
        assert bad.sum().item()==0 and relative.max().item()<1.e-5
        return dict(binary=self.symbol,mode=self.mode,steps=len(self.logs),
                    expert_mismatch=int(bad.sum()),changed_weights=int(changed.sum()),
                    max_l2=float(relative.max()),verified=True)
