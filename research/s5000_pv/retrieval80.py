"""Explain the gap between whole-question success and hits on separate fields.

This is a diagnostic on existing outputs. There is no change to the task,
the extraction rule, or the class of prompts during generation.
"""
import json
from pathlib import Path
import argparse
import numpy as np

from audit import read
from score57 import request, TEMPLATES
from stage35 import stat

DATA=Path(__file__).resolve().parent/"evidence"
CATEGORIES=("exact","one_wrong","two_or_more_wrong","order_only","count_wrong")
DESIGN={"fresh57":("","-matched","-frozen"),"ret57":("","-matched","-frozen"),
        "single83":("fresh57","single83","fresh57-frozen")}


def summary(r):
    h=r["retrieval"]
    hit=sum(h["hit"])
    if h["parsed"]!=8:
        cls=4
    elif r["correct"]:
        cls=0
    elif h["unordered"]==8:
        cls=3
    else:
        cls=1 if hit==7 else 2
    assert 0<=hit<=h["unordered"]<=8 and (cls==0)==bool(r["correct"])
    return cls,hit


def study(data,run):
    name="recheck" if run=="ret57" else "fresh"
    labels=("r44","budget" if run=="single83" else "matched","frozen")
    files=[data/((s if run=="single83" else run+s)+".jsonl.gz") for s in DESIGN[run]]
    heads,groups=zip(*(read(p) for p in files))
    board,={h["gpu"] for h in heads}
    first=groups[0]
    modes=("candidate","candidate","frozen") if run=="single83" else ("candidate","matched","frozen")
    if run=="single83":
        assert heads[1]["retrieval_r51_only"] and heads[1]["budget51"]
        assert not heads[0].get("budget51") and not heads[2].get("budget51")
    for arm,mode in zip(groups,modes,strict=True):
        request(name,arm)
        assert all(r["mode"]==mode and r["input_hash"]==s["input_hash"] for r,s in zip(arm,first,strict=True))
    rng=np.random.default_rng(80261227)
    out=dict(board=board,run=run,labels=labels,classes=CATEGORIES,reps=20000,templates={})
    for code,template in enumerate(TEMPLATES):
        pick=[i for i,r in enumerate(first) if r["retrieval"]["template"]==code]
        n=len(pick)
        assert n==(64 if run=="ret57" else 256)
        a=np.array([[summary(r[i]) for i in pick] for r in groups],dtype=int)
        entries={}
        metrics=[]
        for label,arm in zip(labels,a,strict=True):
            cls,hits=arm.T
            freq=np.bincount(cls,minlength=5)
            histogram=np.bincount(8-hits,minlength=9)
            assert int(histogram@np.arange(9))+hits.sum()==8*n
            entries[label]=dict(counts=freq.tolist(),by_misses=histogram.tolist(),
                                total_ordered=int(hits.sum()),n=n)
            metrics.append(np.stack([cls==0,hits/8],axis=1))
        result=out["templates"][template]=dict(arms=entries,deltas={})
        for l,r in ((0,2),(1,2),(0,1)):
            d=(metrics[l]-metrics[r])*100
            boot=np.zeros((20000,2))
            for i in range(0,len(boot),200):
                idx=rng.integers(n,size=(200,n))
                boot[i:i+200]=d[idx].mean(1)
            trans=np.zeros((5,5),dtype=int)
            np.add.at(trans,(a[r,:,0],a[l,:,0]),1)
            assert (trans.sum(0)==entries[labels[l]]["counts"]).all()
            assert (trans.sum(1)==entries[labels[r]]["counts"]).all()
            result["deltas"][labels[l]+" vs "+labels[r]]=dict(
                delta_pp=stat(d.mean(0),boot),losses=int(trans[0,1:].sum()),
                wins=int(trans[1:,0].sum()),from_reference_to_candidate=trans.tolist())
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("run",choices=DESIGN)
    a=p.parse_args()
    result=study(DATA,a.run)
    path=DATA/("miss80-"+a.run+".json")
    path.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    print(path,result["templates"]["row"]["deltas"]["r44 vs frozen"])
