"""Compare real denominators with the last-half-cell prediction, all short rows.

R and guarded r differ only in the upper scalar range. The unchanged oracle
defines the acceptance result. Wrap-around is a falsifiable diagnostic model,
not a replacement for that oracle.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from early_rows import original_order


def energy(z):
    return z.square().sum(1,dtype=torch.float64)


def snapshot(path,ctx):
    return torch.load(path/f"first-{ctx}.pt",map_location="cpu",weights_only=True)


def compare(base,fixed,ctx):
    from pv_rounding import fast_weights
    a,b=snapshot(base,ctx),snapshot(fixed,ctx)
    assert a["key_tile"]==b["key_tile"]==384
    assert not a["repair_plan"] and not b["repair_plan"]
    for key in ("center","inverse","q","k","v","qs","ks","factors"):
        assert torch.equal(a[key],b[key]),key
    q,k,v,qs,ks=[a[key] for key in ("q","k","v","qs","ks")]
    ctr=original_order(a["center"],a["inverse"])
    old=original_order(a["mass"],a["inverse"])
    new=original_order(b["mass"],b["inverse"])
    assert all(t.isfinite().all() for t in (ctr,old,new))
    counts=Counter()
    affected={}
    numerator=denominator=predicted_error=adjusted_error=0.
    largest=largest_adjusted=0.
    for head in range(32):
        h=head//8
        gain=float(a["factors"][h])
        assert gain in (1.,16.)
        changed=Counter()
        col=ks[h,None]
        keys=torch.arange(ctx)[None,:]
        vv=v[h].half().float()
        for first in range(0,8192,256):
            rows=slice(first,first+256)
            pos=ctx-8192+torch.arange(first,first+256)[:,None]
            visible=keys<=pos
            causal=keys>=(pos//64*64)//384*384
            scale=torch.where(causal,gain,1.)
            row=qs[head,rows,None]
            raw=torch._int_mm(q[head,rows].contiguous(),k[h].T).float()
            x=(-raw/160000.).half().mul_((row*160000.).half()).mul_(col.half())
            anchor=ctr[rows,head,None]
            rebase=2.77258872224 if gain==16. else 0.
            bias=torch.where(causal,anchor+rebase,anchor)
            coord=x-(-11.15625-bias).half()
            halfcell=visible&(coord==31.984375)
            seam=halfcell&(x<=(20.8125-bias).half())
            protected=halfcell&(x<=(18.8125-bias).half())
            flag=seam.any(1)
            p=fast_weights(raw,row,col,anchor,causal,rebase,visible)*scale
            assert not p[seam].count_nonzero()
            # 1023.5 is half way between the final entry (zero) and the
            # hypothetical next entry, slot zero (65504).
            wrapped=torch.where(seam,32752.*scale,p)
            mass=p.sum(1)
            predicted=wrapped.sum(1)
            assert (mass>0).all()
            before=old[rows,head]
            after=new[rows,head]
            jump=(before-mass).abs()>.001*mass
            norm=(p@vv/mass[:,None]).bfloat16().float()
            alternate=(wrapped@vv/predicted[:,None]).bfloat16().float()
            measured=a["output"][rows,head].float()
            adjusted=b["output"][rows,head].float()
            ref=energy(norm)
            off=energy(measured-norm)
            err=energy(adjusted-norm)
            bad=off>ref*.0001
            for label,mask in dict(halfcell=halfcell.any(1),predicted=flag,measured=jump,
                                   false_positive=flag&~jump,false_negative=~flag&jump,
                                   old_bad_output=bad,new_bad_output=err>ref*.0001,
                                   prediction_wrong_output=flag!=bad,
                                   guard_predicted=protected.any(1),
                                   guard_measured=(after-mass).abs()>.001*mass,
                                   changed_outputs=(measured!=adjusted).any(1),
                                   changed_outside_flag=(~flag)&(measured!=adjusted).any(1)).items():
                changed[label]+=int(mask.sum())
            largest=max(largest,float(((predicted-before).abs()/predicted).max()))
            largest_adjusted=max(largest_adjusted,float(((mass-after).abs()/mass).max()))
            numerator+=float(off.sum())
            denominator+=float(ref.sum())
            predicted_error+=float(energy(measured-alternate).sum())
            adjusted_error+=float(err.sum())
        counts.update(changed)
        if changed["predicted"]+changed["measured"]+changed["guard_measured"]>0:
            affected[head]=dict(changed)
        if (head+1)%8==0:
            print("ENDPOINT",ctx,head+1,counts["predicted"],counts["measured"],flush=True)
    return dict(rows=8192*32,identical_input=True,no_repairs=True,counts=dict(counts),
                max_mass_relative_error_if_wrapped=largest,
                max_guarded_mass_relative_error=largest_adjusted,
                l2_before=(numerator/denominator)**.5,l2_after=(adjusted_error/denominator)**.5,
                l2_before_vs_wrap_hypothesis=(predicted_error/denominator)**.5,affected=affected)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original",type=Path)
    parser.add_argument("protected",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.original.resolve()))
    artifacts=json.loads((Path(__file__).parent/"evidence/interpolation_builds.json").read_bytes())
    files={}
    for name,folder in (("R",args.original),("r",args.protected)):
        assert sha256((folder/"p800_critical_early_kv.xpubin").read_bytes()).hexdigest()==artifacts[name]["binaries"]["early"]
        files[name]=sha256((folder/"pv_rounding.py").read_bytes()).hexdigest()
    assert files["R"]==files["r"]==artifacts["R"]["files"]["benchmarks/kunlun_p800/harness/pv_rounding.py"]
    result=dict(oracle=files["R"],contexts={ctx:compare(args.original,args.protected,ctx) for ctx in (8192,16384)})
    with args.output.open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write("\n")
