"""Condition each calculation on exactly the same quantized Q/K and expanded V.

This is an offline numerical counterfactual, not a kernel acceptance test.
The FP32 baseline sees the INT32 dot and stored row/column scales. Neither
the original unquantized input nor another model trajectory is substituted.
"""
import math

import torch

AXES=("store","scale16","ew16","pv","output","ew32_control")


def normalized(score,visible,v):
    score.masked_fill_(~visible,float("-inf"))
    return score.softmax(-1)@v


class SoftmaxAudit:
    def __init__(self):
        self.energy=torch.zeros(3,dtype=torch.float64)
        self.gram=torch.zeros((len(AXES),len(AXES)),dtype=torch.float64)
        self.rows=self.pairs=self.repaired=self.blocks=0
        self.degenerate=0

    def begin(self,head,first):
        assert self.blocks==head*128+first//64
        self.blocks+=1

    def panel(self,*unused):
        pass

    def probabilities(self,raw,qs,ks,anchors,causal,gain,live,v,repaired):
        from pv_rounding import wide_weights
        assert raw.shape==live.shape and raw.shape[0]==512
        assert qs.shape==(512,1) and ks.shape==(1,raw.shape[1])
        # Match the stable FP32 order used for the repair logits. The
        # integer dot is shared; change only scaling, interpolation, PV.
        self.base=normalized(raw*qs.float()*ks.float(),live,v)
        stored=(raw/160000.).half()
        factor=(qs*160000.).half()
        self.store=normalized(stored.float()*factor.float()*ks.half().float(),live,v)
        self.scale=normalized((stored*factor*ks.half()).float(),live,v)
        # Same anchors, same repair decisions. The wide interpolation can
        # saturate on inputs designed for a different range. Never discard
        # a row silently and never call this control the archived kernel.
        w=wide_weights(raw,qs,ks,anchors,causal,math.log(gain),live)
        w[:,causal.flatten()]*=gain
        self.fix=torch.zeros(512,dtype=torch.bool) if repaired is None else repaired
        mass=w.sum(1,keepdim=True)
        bad=~((mass>0.)&mass.isfinite()).flatten()
        self.degenerate+=int((bad&~self.fix).sum())
        self.wide=(w@v)/mass
        self.wide[bad]=self.base[bad]

    def finish(self,y,yq,dq,d,pairs):
        self.rows+=y.size(0)
        self.pairs+=int(pairs.sum())
        self.repaired+=int(self.fix.sum())
        assert (pairs[self.fix]==0).all() and torch.equal(y[self.fix],yq[self.fix])
        self.wide[self.fix]=y[self.fix]
        for i,t in enumerate((self.base,y,yq.bfloat16().float()-self.base)):
            self.energy[i]+=t.double().square().sum()
        steps=[x.double() for x in (self.base,self.store,self.scale,y,yq,yq.bfloat16().float())]
        terms=[b-a for a,b in zip(steps,steps[1:])]
        terms.append(self.wide.double()-steps[0])
        block=torch.stack(terms).reshape(len(AXES),-1)
        assert block.isfinite().all()
        self.gram+=block@block.T

    def conclude(self,ref,ctx):
        assert self.blocks==512 and self.rows==32*8192 and ref["checked_values"]==self.rows*128
        assert math.isclose(self.gram[:5,:5].sum().item(),self.energy[2].item(),rel_tol=1.e-9,abs_tol=1.e-14)
        assert math.isclose(math.sqrt(self.gram[3,3]/self.energy[1]),ref["algorithm_l2"],abs_tol=1.e-8)
        assert ref["l2"]<.01
        assert math.isclose(self.pairs/(32*8192*(2*ctx-8192+1)//2),ref["fraction_after_repairs"],abs_tol=1.e-12)
        return dict(gram=self.gram.tolist(),energy=self.energy.tolist(),checked=ref["checked_values"],
                    l2=ref["l2"],algorithm_l2=ref["algorithm_l2"],pairs=self.pairs,
                    repaired=self.repaired,invalid_wide=self.degenerate)
