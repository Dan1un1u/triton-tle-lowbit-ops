"""Primary natural-generation estimates. Units are fractions except *_ms.

One contribution per question per arm, equal total weight per task. The
conditional randomization test convolves task-specific binomials under a
symmetric paired null. It is not an equivalence test. No threshold search.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from analyse import speed_delta
from decompose import aligned,load
from stats import DOMAINS, compare, interval


def swap_test(task,delta):
    den=math.lcm(*(int((task==k).sum()) for k in DOMAINS))
    votes=Counter({0:1})
    observed=0
    for k in DOMAINS:
        arr=delta[task==k]
        unit=den//len(arr)
        observed+=int(arr.sum())*unit
        n=int(np.count_nonzero(arr))
        fresh=Counter()
        for j in range(n+1):
            step=(2*j-n)*unit
            ways=math.comb(n,j)
            for offset,times in votes.items():
                fresh[offset+step]+=ways*times
        votes=fresh
    assert sum(votes.values())==1<<int(np.count_nonzero(delta))
    return sum(c for d,c in votes.items() if abs(d)>=abs(observed))/sum(votes.values())


def ratio(task,x,y,n=20000):
    rng=np.random.default_rng(20261229)
    rows=np.zeros((n,2))
    for k in DOMAINS:
        a,b=x[task==k],y[task==k]
        freq=np.bincount(a*2+b,minlength=4)
        joint=rng.multinomial(len(a),freq/len(a),size=n)
        rows[:,0]+=(joint[:,2]+joint[:,3])/len(a)
        rows[:,1]+=(joint[:,1]+joint[:,3])/len(a)
    assert rows[:,0].min()>0
    return interval(rows[:,1]/rows[:,0]-1)


def forks(folder):
    out={}
    with (folder/"forks.csv").open(newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if len(r["left"])==len(r["right"])==1:
                assert r["page_equal"]=="True"
                out[(int(r["case"]),r["left"]+r["right"])]=(int(r["first"]),int(r["by_eos"]))
    return out


def contrast(data,idx,arms,all_forks):
    a,b=arms
    _,task,y=aligned(data,arms)
    x,y=y[a],y[b]
    info=compare(task,x,y)
    info["relative_change"]=info["right"]/info["left"]-1
    info["relative_ci"]=ratio(task,x,y)
    info["exact_swap"]=swap_test(task,y-x)
    tags=Counter()
    split=Counter()
    for case,d in zip(idx,(y-x).tolist()):
        first,before=all_forks[(case,"".join(sorted(arms)))]
        status="identical" if first<0 else "initial" if first==0 else "later" if before else "after"
        assert not d or status in ("initial","later")
        tags[status]+=1
        if d:
            split[status+("_won" if d>0 else "_lost")]+=1
    info["first_fork"]=dict(tags)
    info["changed_em"]=dict(split)
    source,dest=([data[key][i] for i in idx] for key in arms)
    info["clock"]=speed_delta(source,dest)
    if arms in ("EF","ZU"):
        assert all(rec["table"]==str(table) for seq,table in [(source,24),(dest,29)] for rec in seq)
        for j in range(0,len(idx),4):
            batch=list(zip(source[j:j+4],dest[j:j+4]))
            assert sum(int(l["seq"]) < int(r["seq"]) for l,r in batch)==2
            assert all(l["run"]==r["run"] and abs(int(l["seq"])-int(r["seq"]))==4 for l,r in batch)
        info["per_order"]={}
        for first in (True,False):
            selected=[(l,r) for l,r in zip(source,dest) if (int(l["seq"]) < int(r["seq"]))==first]
            saving=[(float(l["wall_s"])-float(r["wall_s"]))*1000 for l,r in selected]
            info["per_order"]["E_first" if first else "F_first"]=dict(n=len(saving),mean_ms=float(np.mean(saving)),
                                                                         median_ms=float(np.median(saving)))
    return info


def describe(folder):
    data=load(folder)
    raw=forks(folder)
    idx,task,y=aligned(data,"ABEF")
    assert all(sorted(data[a])==idx for a in "ABEF") and len(idx)%4==0
    assert all(i%4==int(data[a][i]["slot"]) for a in "ABEF" for i in idx)
    result=dict(n=len(idx),n_task=dict(Counter(task.tolist())),contrasts={})
    for ab in ("AB","AE","AF","BE","BF","EF"):
        result["contrasts"][ab]=contrast(data,idx,ab,raw)
    if "U" in data:
        for ab in ("FU","BU","AU"):
            assert sorted(data["U"])==idx
            result["contrasts"][ab]=contrast(data,idx,ab,raw)
    if "Z" in data and "U" in data:
        from decompose import weighted
        assert sorted(data["Z"])==idx
        for ab in ("EZ","BZ","AZ","ZU"):
            result["contrasts"][ab]=contrast(data,idx,ab,raw)
        _,t,s=aligned(data,"EFZU")
        result["interaction"]=weighted(t,(s["U"]-s["Z"])-(s["F"]-s["E"]))
    overlap={}
    for key in ("A","B"):
        for state in (1,0):
            z=(y[key]==state)
            overlap[key+("_lost" if state else "_won")]={
                "both":int((z&(y["E"]!=state)&(y["F"]!=state)).sum()),
                "only_E":int((z&(y["E"]!=state)&(y["F"]==state)).sum()),
                "only_F":int((z&(y["E"]==state)&(y["F"]!=state)).sum()),
            }
    result["overlap"]=overlap
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    path=p.parse_args().folder
    info=describe(path)
    (path/"decision.json").write_bytes((json.dumps(info,indent=2,allow_nan=False)+"\n").encode("utf-8"))
    for key,line in info["contrasts"].items():
        print(key,info["n"],"pp %.3f [%.3f,%.3f]"%tuple(100*n for n in [line["change"],*line["ci"]]),
              "swap %.4g"%line["exact_swap"],line["changed_em"])
    print(info["overlap"])
