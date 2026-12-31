"""Diagnose the EW table in the 8K/16K short kernel, outside any timed run.

Use compare_compact unchanged for the implementation gate. Differences against
ideal softmax and alternative clipping conventions below are diagnostics only.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch


def original_order(value, inverse):
    return value.flatten().index_select(0,inverse.flatten().long()).view(
        16,4,8,8,64).permute(0,2,4,1,3).contiguous().view(8192,32)


def squared(t):
    return t.float().square().sum(-1,dtype=torch.float64)


def summarize(state, head, reverse):
    from pv_rounding import fast_weights
    bank=head//8
    center=original_order(state["center"],state["inverse"])[:,head]
    mass=original_order(state["mass"],state["inverse"])[:,head]
    q,k,v,qs,ks=(state[key] for key in ("q","k","v","qs","ks"))
    assert q.dtype==k.dtype==torch.int8
    ctx=k.shape[1]
    counts=torch.arange(ctx)[None,:]
    tile=state["key_tile"]
    gain=float(state["factors"][bank])
    assert gain in (1.,16.) and tile==384
    repair={start:set(rows) for start,rows in state["repair_plan"]}
    chunks=[]
    for a in range(0,8192,256):
        sl=slice(a,a+256)
        index=torch.arange(a,a+256)
        active=torch.tensor([(head,i//128%4) not in repair.get(i//512*512,set()) for i in index.tolist()])
        pos=index[:,None]+ctx-8192
        mask=counts<=pos
        tail=counts>=(pos//64*64)//tile*tile
        scale=torch.where(tail,gain,1.)
        raw=q[head,sl].float()@k[bank].float().T
        row=qs[head,sl,None].float()
        col=ks[bank,None,:].float()
        anchor=center[sl,None]
        x=(raw/160000.).half().mul_((row*160000.).half()).mul_(col.half())
        delta=torch.where(tail,anchor+math.log(gain),anchor)
        coord=(delta+11.15625).half()-x if reverse else x-(delta-20.8125).half()
        p=fast_weights(raw,row,col,anchor,tail,math.log(gain),mask)*scale
        va=v[bank].half().float()
        out=state["output"][sl,head].float()
        def result(prob):
            return ((prob@va)/prob.sum(1,keepdim=True).clamp_min(1.e-20)).bfloat16().float()
        ref=result(p)
        ideal=(torch.softmax((raw*row*col).masked_fill(~mask,-torch.inf),1)@va).bfloat16().float()
        under=(coord<0.)&mask
        over=(coord>31.96875)&mask
        row_error=squared(ref-out)
        mx=(row_error/squared(ref).clamp_min(1.e-20)).sqrt()
        devmass=mass[sl]
        valid=active & (p.sum(1)>0)
        info=dict(valid=valid,error=row_error,norm=squared(ref),ref_mass=p.sum(1),mass=devmass,
                  lo=under.sum(1),hi=over.sum(1),row_l2=mx,
                  coord_lo=coord.masked_fill(~mask,torch.inf).amin(1).float(),
                  coord_hi=coord.masked_fill(~mask,-torch.inf).amax(1).float(),
                  ideal_norm=squared(ideal),ideal_err=squared(out-ideal),ref_ideal=squared(ref-ideal),
                  top_saturated=((p/scale)>65000.).sum(1))
        # All predictors are fixed a priori. A row-level match alone is not
        # grounds to change the validation contract.
        if reverse:
            far=over
            for name,edge,value in (("wrapped",far,65472.),("low_zero",under,0.),
                                     ("above_one",far,1.),("subnormal",far,2.**-24)):
                if bool(edge.any()):
                    alt=torch.where(edge,scale*value,p)
                    info[name]=squared(out-result(alt))
                else:
                    info[name]=row_error
        chunks.append(info)
    data={k:torch.cat([d[k] for d in chunks]) for k in chunks[0]}
    valid=data["valid"]
    bad=(data["row_l2"]>.01)&valid
    def l2(err,norm="norm"):
        return math.sqrt(float(data[err][valid].sum()/data[norm][valid].sum()))
    def count(tag,where):
        return int(((data[tag]>0)&where).sum())
    ranked=torch.argsort(data["error"].masked_fill(~valid,-1),descending=True)[:5].tolist()
    tags=("lo","hi","top_saturated")
    return dict(head=head, gain=gain, unprotected=int(valid.sum()),
                over_one_percent=int(bad.sum()),full_fast_only_l2=l2("error"),
                actual_vs_stable=l2("ideal_err","ideal_norm"),oracle_vs_stable=l2("ref_ideal","ideal_norm"),
                endpoints={k:[count(k,valid),count(k,bad)] for k in tags},
                alternatives={k:l2(k) for k in ("wrapped","low_zero","above_one","subnormal") if k in data},
                relative_mass_mismatches=int((((data["mass"]-data["ref_mass"]).abs()>
                                               .001*data["ref_mass"])&valid).sum()),
                examples=[dict(row=r,**{k:float(data[k][r]) for k in (
                    "lo","hi","row_l2","coord_lo","coord_hi","mass","ref_mass","top_saturated")})
                          for r in ranked])


def run(folder,reverse):
    sys.path.insert(0,str(folder))
    from validate_live import compare_compact
    import pv_rounding
    assert Path(pv_rounding.__file__).parent==folder
    assert ("hi - x" in (folder/"pv_rounding.py").read_text())==reverse
    builds=json.loads((folder/"k640-build.json").read_bytes())
    for path in ("pv_rounding.py","validate_live.py"):
        assert builds["sources"][path]==hashlib.sha256((folder/path).read_bytes()).hexdigest()
    out=dict(early=builds["early"],reverse=reverse,contexts={})
    for ctx in (8192,16384):
        state=torch.load(folder/f"first-{ctx}.pt",map_location="cpu",weights_only=True)
        oracle=compare_compact(state)
        heads=sorted({24,27,30}|{i for i,x in enumerate(oracle["head_l2"]) if x>.01})
        details=dict(oracle=oracle,repairs=sum(len(g) for _,g in state["repair_plan"]),
                     observations=[summarize(state,i,reverse) for i in heads])
        out["contexts"][ctx]=details
        print("EARLY_CHECK",ctx,oracle["l2"],heads,flush=True)
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--reverse",action="store_true")
    args=cli.parse_args()
    data=run(args.folder.resolve(),args.reverse)
    with args.output.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
