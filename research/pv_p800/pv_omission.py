"""Negative controls for the actual P127 exposure. No new XPU path or timing.

All alternatives see the same QK scores, anchors and repair mask. The mean
controls use exact FP32 tile masses and per-panel V means FOR FREE. They
do not describe an available kernel or an information-theoretic bound.
"""
import math
import torch

METHODS=("integer","omit","centroid","mass_only","mass_with_centroid")


class Omission:
    def __init__(self):
        self.blocks=0
        self.rows=0
        self.hits=0
        self.pairs=0
        self.invalid=0
        self.lost=0.
        self.reference=0.
        self.gram=torch.zeros((len(METHODS),len(METHODS)),dtype=torch.double)

    def begin(self,h,first):
        assert self.blocks==128*h+first//64
        self.blocks+=1
        self.width=0

    def seed(self,num,mass):
        # The caller accumulates into its arguments after leaving this hook.
        self.num=num.clone()
        self.mass=mass.clone()
        self.estimated=torch.zeros_like(num)
        self.addback=torch.zeros_like(num)

    def panel(self,u,code,scale,v,vc,vg,inverse):
        self.width+=u.size(2)
        orig=u.sum(2).reshape(-1,1)[inverse]
        decoded=(code.sum(2,keepdim=True)/scale).reshape(-1,1)[inverse]
        center=v.mean(0,keepdim=True)
        self.estimated+=orig*center
        self.addback+=(orig-decoded)*center

    def finish(self,y,yq,dq,d,pairs):
        self.reference+=float(y.double().square().sum())
        self.rows+=len(y)
        keep=pairs>0
        assert torch.equal(y[~keep],yq[~keep])
        if not keep.any():
            return
        assert (pairs[keep]==self.width).all()
        self.hits+=int(keep.sum())
        self.pairs+=int(pairs.sum())
        full=d[keep].double()
        partial=self.mass[keep].double()
        assert (full>0).all() and (dq[keep]>0).all()
        self.invalid+=int((partial<=0).sum())
        self.lost+=float((1-partial/full).sum())
        base=self.num[keep].double()
        local=yq[keep].double()
        mixture=local*dq[keep].double()
        candidates=(local,base/partial.clamp_min(1.e-20),
                    (base+self.estimated[keep].double())/full,
                    mixture/full,(mixture+self.addback[keep].double())/full)
        diff=(torch.stack(candidates)-y[keep].double()).flatten(1)
        self.gram+=diff@diff.T

    def conclude(self,ref,ctx):
        assert self.rows==32*8192 and self.blocks==512
        assert self.rows*128==ref["checked_values"]
        assert math.isclose(self.pairs/(self.rows*(ctx-4095.5)),ref["fraction_after_repairs"],abs_tol=1.e-12)
        assert abs(math.sqrt(self.gram[0,0].item()/self.reference)-ref["algorithm_l2"])<1.e-8
        assert ref["l2"]<.01 and ref["max_head_l2"]<.01 and torch.isfinite(self.gram).all()
        return dict(checked=ref["checked_values"],l2=ref["l2"],algorithm_l2=ref["algorithm_l2"],
                    reference=self.reference,invalid=self.invalid,lost=self.lost,hits=self.hits,
                    pairs=self.pairs,gram=self.gram.tolist())
