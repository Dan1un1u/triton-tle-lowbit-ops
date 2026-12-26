"""Protect high-risk tiles using only the bank peak available after EW.

The mask is applied to 64x640 banks and sharing across a GQA task is not
assumed. The oracle ranks tile errors from the floating reference. It cannot
be used as an inference policy. This is a sampled diagnostic, not acceptance.
"""
import json
import math
from pathlib import Path
from collections import defaultdict

import torch
from gain_sweep import energy, panel_set


def screen(layer,banks=12):
    a=torch.load(f"/input/tail-layer-{layer}.pt",map_location="cpu",weights_only=True)
    b=torch.load(f"/states/state-{layer}.pt",map_location="cpu",weights_only=True)
    result=defaultdict(lambda:[0.,0.,0.,0.])
    for h,band,end,p,v,prefix in panel_set(a,b,banks):
        high=end//640*640
        left=640
        n=(high-left)//640
        w=p[:,left:high].view(64,n,640).transpose(0,1).contiguous()
        peak=w.amax((1,2),keepdim=True)
        code=(w*127./peak.clamp_min(1.e-7)).round().clamp(0,127)
        scaled=code*(peak.clamp_min(1.e-7)/127.)
        true=v[left:high].view(n,640,128)
        shift=prefix.mean(0)
        level=prefix.abs().amax(0).clamp_min(1.e-5)*1.4/127.
        quantized=((true-shift)/level).round().clamp(-128,127)*level+shift
        diff=scaled@quantized-w@true
        dm=(scaled-w).sum(-1,keepdim=True)
        den=p.sum(1)[:,None]
        ref=(p@v)/den
        norm=energy(ref)
        err=diff-dm*ref
        oracle=(err/den).square().sum((1,2))
        def record(label,pick):
            if pick.dtype==torch.bool:
                pick=pick.flatten()
                count=int(pick.sum())
            else:
                count=pick.numel()
            def save(name,out):
                row=result[name]
                row[0]+=energy(out-ref)
                row[1]+=norm
                row[2]+=count*640/end
                row[3]+=1
            chosen=diff[pick].sum(0)
            mass=dm[pick].sum(0)
            save(label+"/coded",(ref*den+chosen)/(den+mass).clamp_min(1.e-20))
            save(label+"/exact",ref+(chosen-mass*shift)/den)
        for fraction in (.05,.1,.2,.25,.33,.5,.75,1.):
            count=round(n*fraction)
            record(f"oracle_{fraction}",oracle.argsort()[:count])
            record(f"prefix_{fraction}",torch.arange(count))
            record(f"remote_{fraction}",torch.arange(count)+n//2-count//2)
            record(f"low_{fraction}",peak.flatten().argsort()[:count])
            record(f"spread_{fraction}",peak.flatten().div(w.mean((1,2)).clamp_min(1e-25)).argsort()[:count])
        for e in range(-16,0):
            record(f"peak_2e{e}", peak<2.**e)
            record(f"l2gate_2e{e}", peak.amax()*2.**e>peak)
        for cap in (16,32,64,100,150,200,300):
            record(f"par_{cap}",peak.flatten()<cap*w.mean((1,2)))
        if not band: print(layer,h)
    return {k:[math.sqrt(v[0]/v[1]),v[2]/v[3]] for k,v in result.items()}


if __name__=="__main__":
    torch.set_num_threads(5)
    values={}
    for layer in (144,191):
        values[layer]=screen(layer,24)
        Path("protection.json").write_text(json.dumps(values,indent=2))
