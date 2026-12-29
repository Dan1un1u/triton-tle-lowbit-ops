"""Untimed last projection, conditional on the two recorded hidden states.

Recompute every vocabulary logit in FP32. A counterfactual decision at a
fixed prefix is not an end-to-end score. Emit no token, logit vector or text.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from components import MODEL
from experts import Matrix
from trajectory import read,open_trace,save


def inspect(folder,i,w):
    root=folder/"trace-private"/str(i)
    x=open_trace(root/"observations.pt")
    h=open_trace(root/"head.pt")
    assert h.shape==(128,2048) and h.dtype==torch.bfloat16
    measured=x["logits"].float()
    scores=h.float()@w.T
    assert scores.shape==measured.shape and torch.isfinite(scores).all()
    original=x["picked"]
    assert torch.equal(measured.gather(1,original[:,None]).view(-1),measured.amax(1))
    ref=scores.bfloat16().float()
    actual=measured.topk(2,dim=1).values
    top=scores.topk(2,dim=1).values
    tie=actual[:,0]==actual[:,1]
    same=ref.argmax(1)==original
    high=scores.argmax(1)
    return dict(original=original,high=high,match=same,tie=tie,
                gap=top[:,0]-top[:,1],same_bits=(ref==measured).float().mean(1),
                bf16=(measured==measured.bfloat16().float()).float().mean(1),
                high_vs_actual=scores.gather(1,high[:,None]).view(-1)-scores.gather(1,original[:,None]).view(-1))


def compare(args,w):
    l,r=[read(a/"results/study.json") for a in (args.e,args.f)]
    ref=read(args.natural/"results/study.json")
    assert l["completed"] and r["completed"] and l["teacher_forced"] and r["teacher_forced"]
    assert l["device_uuid"]==r["device_uuid"]==ref["device_uuid"]
    assert l["arm"]==l["source"]==r["source"]=="E" and r["arm"]=="F"
    request={(v["arm"],v["case"]):v for v in ref["samples"] if v["phase"]=="main"}
    stat=Counter()
    items=[]
    assert len(l["observations"])==len(r["observations"])
    for a,b in zip(l["observations"],r["observations"]):
        assert not a["matched"] and not b["matched"]
        for key in ("case","page","teacher_digest","request"):
            assert a[key]==b[key]
        i=a["case"]
        x,y=[inspect(p,i,w) for p in (args.e,args.f)]
        row,other=request["E",i],request["F",i]
        assert a["page"]==row["page"]==other["page"]
        assert x["original"].tolist()==row["ids"]
        def first(left,right):
            dif=(left!=right).nonzero().flatten()
            return int(dif[0]) if dif.numel() else -1
        ix=first(x["original"],y["original"])
        direct=first(torch.tensor(row["ids"]),torch.tensor(other["ids"]))
        assert ix==direct,(i,ix,direct)
        n=min(row["score"]["response_tokens"]+1,128,ix+1 if ix>=0 else 128)
        live=0<=ix<n
        stable=1
        for g in x,y:
            stat["observed_choices"]+=n
            stat["round_agreement"]+=int(g["match"][:n].sum())
            stat["would_change"]+=int((g["high"][:n]!=g["original"][:n]).sum())
            stat["ties"]+=int(g["tie"][:n].sum())
            stat["exact_fraction_sum"]+=float(g["same_bits"][:n].double().sum())
            stat["bf16_fraction_sum"]+=float(g["bf16"][:n].double().sum())
            stable &= torch.equal(g["original"][:n-1],g["high"][:n-1])
        change=int(other["score"]["correct"])-int(row["score"]["correct"])
        assert not change or live
        # Both paths must have followed their high precision choice up to this point.
        record=dict(case=i,first=ix,em_change=change,prefix=n,live=live)
        if live:
            agrees=bool(x["high"][ix]==y["high"][ix])
            reproduced=bool(x["match"][ix] and y["match"][ix])
            record.update(tie=[bool(g["tie"][ix]) for g in (x,y)],
                          margin_fp32=[float(g["gap"][ix]) for g in (x,y)],
                          replay_bf16_keeps_both=reproduced,
                          common_after_upcast=agrees,prior_choices_kept=bool(stable))
            stat["live_forks"]+=1
            stat["forks_with_tie"]+=int(any(record["tie"]))
            stat["forks_common_fp32"]+=int(agrees)
            stat["possible_rounding_forks"]+=int(agrees and stable and reproduced)
            if change:
                stat["flips"]+=1
                stat["flips_with_tie"]+=int(any(record["tie"]))
                stat["flips_common_fp32"]+=int(agrees)
                stat["possible_rounding_flips"]+=int(agrees and stable and reproduced)
        items.append(record)
        print("HEAD",i,ix,live,flush=True)
    for k in ("exact_fraction","bf16_fraction"):
        stat[k]=stat.pop(k+"_sum")/stat["observed_choices"]
    return dict(condition="E teacher to earliest fork or first EOS",cases=items,aggregate=dict(stat))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("out","models","natural","e","f"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    with ExitStack() as files:
        m=Matrix(args.models/(MODEL+"-RedHatAI-W8A8"),files,True)
        w=m.get("lm_head.weight")
        assert w.dtype==torch.bfloat16 and tuple(w.shape)==(151936,2048)
        result=compare(args,w.float())
    print(result["aggregate"],flush=True)
    save(args.out,result)
