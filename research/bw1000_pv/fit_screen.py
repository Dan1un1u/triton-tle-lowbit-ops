"""Prefix-only V quantizer diagnostics under identical P codes and protections.

Errors are formed by applying the difference of the two linear operators to
exactly the same probabilities. No new route can pass model admission here.
"""
import argparse
import json
from pathlib import Path

import torch
from pv_delta import Delta
from pv_ref import reference
from fixtures import request
import pv_stage as stage


class Alignment(Delta):
    def __init__(self,end,grouped=False,balanced=False):
        super().__init__()
        self.grouped=grouped
        self.balanced=balanced
        self.factored={}
        self.end=end
        self.replacements=None
        self.bound={}
        self.names=[]

    def prepare(self,offset,quant):
        # All variables are in units of the original 127-step grid, indexed
        # as [head, token, channel]. The observed side excludes the first
        # two protected pages. Future values never decide a parameter.
        h=offset[:,256:self.end]
        q=quant[:,256:self.end]
        assert h.shape[1] > 0
        self.replacements={}
        def avg(x):
            return x.mean(dim=1,keepdim=True)
        def register(name, new, intercept, gain=1.):
            # Encoded value is gain * new. The restored center is increased
            # by intercept, multiplied by the *floating* probability mass.
            error=gain*new[:,256:self.end]+intercept-h
            self.bound[name]=dict(rms=float(error.square().mean().sqrt()),
                                  mean_rms=float(avg(error).square().mean().sqrt()))
            self.replacements[name]=(gain*new-quant,intercept)
            self.names.append(name)
        def encode(x):
            return x.round().clamp_(-127,127)
        if self.balanced:
            zero = torch.zeros_like(h[:,:1])
            # For a query tile beginning at q, the exclusive end of the
            # integer interior is q-128. A 256-token multiplier for the last
            # half-block reads at most through q-1. Wider groups are only
            # legal inside the already visible calibration interval.
            for history in (256,512,1024,2048):
                parts = []
                for segment,size in ((offset[:,:self.end],history),(offset[:,self.end:],256)):
                    v = segment.view(4,-1,size,128)
                    vis = v.clone()
                    if not parts:
                        vis[:,0,:256] = 0
                    a = vis.abs().amax(2,keepdim=True).clamp_min(1.e-5) / 127
                    parts.append((encode(v/a)*a).reshape_as(segment))
                register(f"window{history}",torch.cat(parts,dim=1),zero)
            # Factor the V step into a channel diagonal fitted on history
            # and a token factor available before forming the P peak.
            # Exponents blend pre-existing max fit and root-mean-square.
            rms = avg(h.square()).sqrt().clamp_min(1.e-4)
            for power in (0,.5,1.):
                diag = rms.pow(power)
                x = offset/diag
                r = x.abs().amax(-1,keepdim=True).clamp_min(1.e-5)/127.
                for width in (1,16,32):
                    a = r.view(4,-1,width,1).amax(2,keepdim=True).expand(-1,-1,width,-1).reshape_as(r)
                    tag = f"factor{int(2*power)}x{width}"
                    self.factored[tag]=(encode(x/a)*diag,a.transpose(1,2))
                    self.names.append(tag)
            return
        if self.grouped:
            # V scales read only fully visible 128-key groups. Each of the
            # 128 columns uses the old step times one new block multiplier.
            # The linear perturbation is valid with the old FP16 guards held.
            block=offset.reshape(4,-1,128,128)
            zero=torch.zeros_like(h[:,:1])
            tile=block.abs().amax(2,keepdim=True).clamp_min(1.e-5)/127.
            for channels in (128,32,16,8,4,1):
                factors=tile.view(4,-1,128//channels,channels).amax(-1,keepdim=True)
                factors=factors.expand(-1,-1,-1,channels).reshape_as(tile)
                def save(label,s):
                    code=encode(block/s)*s
                    register(label,code.reshape_as(offset),zero)
                save(f"block{channels}",factors)
                if channels in (16,1):
                    # Upper power of two with one mantissa bit. Never shrink
                    # a scale beyond its empirical 127-code range.
                    m,e=torch.frexp(factors)
                    save(f"grid{channels}",torch.ldexp(torch.ceil(m*4),e-2))
                if channels==16:
                    # Store a short correction for large channels alone.
                    save("boost16",torch.minimum(factors*1.025,torch.ones_like(factors)))
            # Fixed grouping is a control for a fourfold GEMM epilogue.
            for tokens in (64,32):
                small=block.view(4,-1,tokens,128)
                factor=small.abs().amax(2,keepdim=True).clamp_min(1.e-5)/127.
                register(f"token{tokens}",(encode(small/factor)*factor).view_as(offset),zero)
            return
        def affine(name,code):
            c=code[:,256:self.end]
            y=c-avg(c)
            scale=(avg(y*(h-avg(h)))/avg(y.square()).clamp_min(1.e-8)).clamp(.8,1.2)
            register(name,code,avg(h-scale*c),scale)
        register("center_bias",quant,avg(h-q))
        affine("least_squares",quant)
        # Two bounds using the extrema already read for the reference fit.
        upper=h.amax(dim=1,keepdim=True)
        lower=h.amin(dim=1,keepdim=True)
        symmetric=torch.maximum(upper,-lower).clamp_min(.1)/127.
        register("radius",encode(offset/symmetric),torch.zeros_like(upper),symmetric)
        delta=(upper+lower)*.5
        radius=(upper-lower).clamp_min(.2)/254.
        register("midrange",encode((offset-delta)/radius),delta,radius)
        # Quantization phase selection on visible history, with an explicit
        # penalty for a constant error across a diffuse attention window.
        best=torch.full_like(upper,float("inf"))
        phase=torch.zeros_like(best)
        gain=torch.ones_like(best)
        for ratio in (1.,.96875,.90625,.8125):
            for shift in (0.,.25,-.25,.5):
                residual=ratio*encode((h-shift)/ratio)+shift-h
                risk=avg(residual.square())+128*avg(residual).square()
                take=risk<best
                phase=torch.where(take,shift,phase)
                gain=torch.where(take,ratio,gain)
                best=torch.minimum(best,risk)
        optimal=encode((offset-phase)/gain)
        register("moments",optimal,phase,gain)
        register("moments_bias",optimal,avg(h-gain*optimal[:,256:self.end]),gain)
        # Paired and four-token error feedback. This is local to each 128-key
        # interior panel. Avoiding roundoff in a local sum may harm a spike.
        for group in (2,4,8):
            parts=[]
            for t in range(group):
                z=offset[:,t::group]
                carry=z if t==0 else carry+z
                x=encode(carry)
                parts.append(x)
                carry=carry-x
            register(f"feedback{group}",torch.stack(parts,dim=2).reshape_as(offset),
                     torch.zeros_like(upper))

    def __call__(self,inner,codes,step_p,offset,quant,step,mass,left,right,cuts,isolated):
        super().__call__(inner,codes,step_p,offset,quant,step,mass,left,right,cuts,isolated)
        if self.replacements is None:
            self.prepare(offset,quant)
        p=inner.reshape(4,1024,-1)
        dq=(codes.view_as(inner)*step_p).reshape_as(p)
        # Never modify reference weights or their views.
        live=torch.ones((4,1,right-left),device=p.device,dtype=torch.bool)
        for head,cut in cuts:
            if cut<right:
                live[head,:,cut-left:cut-left+128 if isolated else right-left]=False
        dq.masked_fill_(~live,0)
        area=p.masked_fill(~live,0).sum(-1,keepdim=True)
        if self.factored:
            assert (right+255)//256*256 <= right+128
            base=torch.bmm(dq,quant[:,left:right])
            for name,(v,scale) in self.factored.items():
                # Do not modify the exponent, FP32 denominator or mask.
                w=(p*scale[:,:,left:right]).view_as(inner)
                s=w.amax(-1,keepdim=True).clamp_min_(1.e-30)/127.
                restored=((w/s).round_()*s).reshape_as(p).masked_fill_(~live,0)
                changed=torch.bmm(restored,v[:,left:right])
                delta=(changed-base)/mass*step[:,None]
                self.parts.setdefault(name,[]).append(
                    delta.view(4,128,8,128).transpose(0,1).reshape(128,32,128))
        for name,(change,bias) in self.replacements.items():
            delta=(torch.bmm(dq,change[:,left:right])+area*bias)/mass*step[:,None]
            self.parts.setdefault(name,[]).append(
                delta.view(4,128,8,128).transpose(0,1).reshape(128,32,128))


@torch.no_grad()
def assess(keys,layer,grouped=False,balanced=False):
    v=1153
    lead=stage.FRONT[v] if keys==8192 else 0
    delta=Alignment(lead or keys-8192,grouped,balanced)
    raw=request(layer,keys,torch.bfloat16)
    _,_,_,mixed,new,_=reference(
        raw,128,256,stage.edge_width(v),stage.k_correction(v),stage.exp_mode(v),
        127,stage.centered_fit(v),stage.refit(v),False,stage.shift_limits(v,keys),
        [],stage.aligned_v(v),lead,stage.range_factor(v,keys),
        [] if stage.isolated(v,keys) else None,variant=v,decomposition=delta)
    out=delta.finish(mixed,new,lead)
    print(keys,layer,{k:round(max(x)*100,4) for k,x in out["relative"].items()
                      if k=="total" or k in delta.names},flush=True)
    return dict(keys=keys,layer=layer,variant=v,fit=delta.bound,**out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--layers",type=int,nargs="+",default=[0,1,45,47,12,24,36])
    parser.add_argument("--grouped",action="store_true")
    parser.add_argument("--balanced",action="store_true")
    args=parser.parse_args()
    assert not (args.balanced and args.grouped)
    torch.set_num_threads(4)
    assert Path("/cases/inputs.json").exists() and Path("/first/inputs.json").exists()
    data=dict(complete=False,diagnostic=True,grouped=args.grouped,protection="fixed to 1153",tests=[])
    if args.balanced:
        data["balanced"]=True
    path=Path("fit.json")
    for layer in args.layers:
        for keys in (8192,16384,24576,32768):
            data["tests"].append(assess(keys,layer,args.grouped,args.balanced))
            path.write_text(json.dumps(data,allow_nan=False)+"\n")
    data["complete"]=True
    path.write_text(json.dumps(data,allow_nan=False)+"\n")
