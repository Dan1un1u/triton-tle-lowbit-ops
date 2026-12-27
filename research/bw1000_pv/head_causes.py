"""Offline vector-error decomposition on unmodified real KV pages.

Terms are in the coordinates of the final physical output. Store statistics
only. A term's projection onto total error may be negative; the L2 values
are not additive. Keep untouched FP edges and emergency replay in remainder.
"""
import torch


class Projection:
    def __init__(self, prototype):
        self.parts = {k: torch.zeros_like(prototype,dtype=torch.float32)
                      for k in ("p", "v_round", "v_clip", "coupled")}

    def add(self, first, left, right, weights, codes, spacing, center_offset, quant,
            step, local, cuts, mass, redo):
        assert right%128 == left%128 == 0 and right>left
        w = weights[:, :, left:right]
        dw = (codes.view(4,1024,-1,128)*spacing).view_as(w)-w
        x = center_offset[:,left:right]
        dv = quant[:,left:right]
        if local is not None:
            scale = local[:,left//128:right//128]
            v = (dv.reshape(4,-1,128,128)*scale).reshape_as(x)
            rounded = torch.round(x.view(4,-1,128,128)/scale)
            floor = (rounded*scale).reshape_as(x)
        else:
            v = dv
            floor = x.round()
        err, clip = floor-x, v-floor
        for h,cut in cuts:
            if cut<right:
                assert cut>=left
                for tensor in (err,clip):
                    tensor[h,cut-left:]=0
                dw[h,:,cut-left:]=0
        gain = step[:,None,:]/mass
        if redo is not None:
            gain = torch.where(redo,0.,gain)
        for name,lhs,rhs in (("p",dw,x),("v_round",w,err),
                             ("v_clip",w,clip),("coupled",dw,err+clip)):
            out=torch.bmm(lhs,rhs)*gain
            self.parts[name][first:first+128].copy_(
                out.view(4,128,8,128).transpose(0,1).reshape(128,32,128))

    def finish(self, expected, actual):
        axes=(0,2)
        diff=actual-expected
        power=diff.square().sum(axes)
        base=expected.square().sum(axes)
        residual=diff-sum(self.parts.values())
        out={}
        for name,value in {**self.parts,"remainder":residual}.items():
            out[name]=dict(l2=(value.square().sum(axes)/base.clamp_min(1.e-30)).sqrt().tolist(),
                           proj=((diff*value).sum(axes)/power.clamp_min(1.e-30)).tolist())
        out["closure"]=max(abs(1-sum(t["proj"][h] for t in out.values()))
                           if power[h]>1.e-30 else 0 for h in range(32))
        assert out["closure"]<1.e-4
        out["rms"]=(base/(actual.shape[0]*actual.shape[2])).sqrt().tolist()
        return out
