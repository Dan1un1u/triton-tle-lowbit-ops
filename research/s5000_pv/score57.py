"""Analyze only the three-way, unforced retrieval accuracy controls.

Keep questions paired and stratify the resample by template. Treat 8 fields
as a cluster. This script explicitly rejects any request with timing data.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from audit import read
from proof_chain import audit
from retrieval57 import PIN,verify,schedule
from stage35 import stat

NAMES=("candidate","frozen","matched")
REPS=20000
METRICS=("exact","field","unordered")
TEMPLATES=("row","chinese","xml")


def request(group, rows):
    ids=verify(PIN.read_text().splitlines())
    order=schedule(group)
    assert len(order)==len(rows)
    samples=[]
    for i,(seed,r) in enumerate(zip(order,rows,strict=True)):
        d=r["retrieval"]
        assert (r["index"],r["domain"],r["input_hash"])==(i,"lookup",ids[seed])
        assert seed==d["seed"] and seed%3==d["template"]
        assert sorted(d["band"])==list(range(8))
        assert len(d["offset"])==8 and [x==0 for x in d["offset"]]==d["hit"]
        assert sum(d["hit"])==8*r["fields"] and sum(d["hit"])<=d["unordered"]<=8
        assert r["correct"]==(sum(d["hit"])==d["parsed"]==8)
        assert 0<=r["response_tokens"]<=128
        assert not ({"wall_s","decode_s","prefill_s"}&r.keys())
        samples.append([float(r["correct"]),r["fields"],d["unordered"]/8])
    return np.asarray(samples,dtype=float)*100


def slices(rows,mask):
    retained=[r["retrieval"] for r,keep in zip(rows,mask,strict=True) if keep]
    hits=np.array([x["hit"] for x in retained])
    bands=np.array([x["band"] for x in retained])
    ordered=np.take_along_axis(hits,bands.argsort(axis=1),axis=1)
    count=np.bincount(8-hits.sum(1),minlength=9)
    offsets=[v for x in retained for v in x["offset"] if v!=0]
    return dict(incorrect=count.tolist(),
                by_band=ordered.sum(0).tolist(),by_order=hits.sum(0).tolist(),
                misses=len(offsets),near=sum(v is not None and abs(v)<=2 for v in offsets),
                missing_or_unmapped=sum(v is None for v in offsets),
                other_mapped=sum(v is not None and abs(v)>2 for v in offsets),
                length_not_8=sum(x["parsed"]!=8 for x in retained))


def contrast(groups,raw,mask,seed,names=NAMES):
    mat=raw[mask]
    fmt=np.array([x["retrieval"]["template"] for x in groups[0]])[mask]
    assert len(set(fmt))==3
    rng=np.random.default_rng(seed)
    sums=np.zeros((REPS,len(names),len(METRICS)),dtype=float)
    for code in range(3):
        v=mat[fmt==code]
        assert len(v)*3==len(mat)
        for i in range(0,REPS,128):
            draws=rng.integers(len(v),size=(min(128,REPS-i),len(v)))
            sums[i:i+len(draws)]+=v[draws].sum(1)
    sums/=len(mat)
    mean=mat.mean(0)
    item=dict(n=len(mat),seed=seed,reps=REPS,arms={},delta_pp={})
    for i,arm in enumerate(names):
        item["arms"][arm]={k:stat(mean[i,j],sums[:,i,j]) for j,k in enumerate(METRICS)}
        item["arms"][arm]["detail"]=slices(groups[i],mask)
        item["arms"][arm]["by_template"]={k:mat[fmt==code,i].mean(0).tolist()
                                           for code,k in enumerate(TEMPLATES)}
    for a,b in ((0,1),(2,1),(0,2)):
        delta=mat[:,a]-mat[:,b]
        key=names[a]+" vs "+names[b]
        item["delta_pp"][key]={k:dict(**stat(mean[a,j]-mean[b,j],sums[:,a,j]-sums[:,b,j]),
                                     wins=int((delta[:,j]>0).sum()),losses=int((delta[:,j]<0).sum()))
                               for j,k in enumerate(METRICS)}
        item["delta_pp"][key]["by_template"]={k:delta[fmt==code].mean(0).tolist()
                                               for code,k in enumerate(TEMPLATES)}
    return item


def analyze(files,op,ir):
    proof=audit(op,files,ir)
    assert proof["diagnostic_only"] and proof["hardware_card"]==proof["op_card"]
    name=proof["retrieval57"]
    groups=[read(f)[1] for f in files]
    mat=np.stack([request(name,g) for g in groups],axis=1)
    idx=np.array(schedule(name))
    subsets={"fresh":idx>=472} if name=="fresh" else {"main":idx<376,"extra":idx>=376,"both":idx>=280}
    names=tuple(proof["modes"])
    if proof.get("budget_validation"):
        assert names==("candidate","previous","frozen") and name=="fresh"
        names=("budget","candidate","frozen")
    else:
        assert names==(("q128","candidate","q8192") if proof.get("query62") else NAMES)
    stats={k:contrast(groups,mat,active,122757+j,names) for j,(k,active) in enumerate(subsets.items())}
    return dict(proof=proof,stats=stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("op",type=Path)
    p.add_argument("ir",type=Path)
    p.add_argument("logs",nargs=3,type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    obj=analyze(args.logs,args.op,args.ir)
    args.out.write_bytes((json.dumps(obj,indent=2,allow_nan=False)+"\n").encode())
    for k,s in obj["stats"].items():
        for arm,a in s["arms"].items():
            print(k,arm,*[round(a[f]["mean"],4) for f in METRICS])
        for pair,r in s["delta_pp"].items():
            print(pair,*[[round(r[f][k],3) for k in ("mean","lo","hi")] for f in METRICS[:2]])
