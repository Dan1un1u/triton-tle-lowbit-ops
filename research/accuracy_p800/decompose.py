"""Paired, task-balanced effects, in fractions of EM. No independent-trial approximation."""
import argparse
from collections import defaultdict
from itertools import permutations
import csv
import json
from pathlib import Path

import numpy as np

from stats import DOMAINS, compare, interval

VENDOR = {
    "A_to_B": {"B":1,"A":-1},
    "projection_when_experts_BF16": {"X":1,"A":-1},
    "projection_when_experts_W8A8": {"B":1,"Y":-1},
    "experts_when_projection_BF16": {"Y":1,"A":-1},
    "experts_when_projection_W8A8": {"B":1,"X":-1},
    "interaction": {"B":1,"X":-1,"Y":-1,"A":1},
    "projection_two_orders": {"X":.5,"A":-.5,"B":.5,"Y":-.5},
    "experts_two_orders": {"Y":.5,"A":-.5,"B":.5,"X":-.5},
}
ORDER = ["AB","Ah","hH","Kk","kB","FT","BT","AT","ET","Fr","Br","Ar","Er","Tr","AX","XB","AY","YB","BC","BN","NM","MC","CP","PV","VQ","QD","DE","EF","EQ",
         "PE","PF","BE","BF","AF","AE","FR","BR","AR","ER","FU","BU","AU","EU","EZ","BZ","AZ","ZU","PG","GQ","PI","PL","VS","VW","SQ","WQ","IG","LG","IS","LW","Nn","Bn","Nm","mC"]


def weighted(tasks,v,draws=20000,seed=291222):
    # Use the same cell order and draws as compare() on binary contrasts.
    if set(np.unique(v))<= {-1,0,1}:
        same=compare(tasks,(v<0).astype(int),(v>0).astype(int),draws=draws,seed=seed)
        return dict(change=same["change"],ci=same["ci"],by_domain={
            k:dict(n=q["n"],delta=q["change"],ci=q["ci"]) for k,q in same["by_domain"].items()})
    rng = np.random.default_rng(seed)
    destinations={}
    estimate = np.zeros(draws)
    for k in DOMAINS:
        arr = v[tasks==k]
        assert len(arr)
        values,frequencies=np.unique(arr,return_counts=True)
        paired=rng.multinomial(len(arr),frequencies/len(arr),size=draws)@values/len(arr)
        destinations[k]=dict(n=len(arr),delta=float(arr.mean()),ci=interval(paired))
        estimate+=paired/3
    return dict(change=sum(v["delta"] for v in destinations.values())/3,ci=interval(estimate),
                by_domain=destinations)


def load(folder):
    data=defaultdict(dict)
    with (folder/"requests.csv").open(encoding="utf-8",newline="") as f:
        for x in csv.DictReader(f):
            if x["phase"]=="main":
                i, arm=int(x["case"]),x["arm"]
                assert i not in data[arm]
                data[arm][i]=x
    return data


def aligned(data,arms):
    idx=sorted(set.intersection(*(set(data[x]) for x in arms)))
    for i in idx:
        assert len({(data[a][i]["input_sha256"],data[a][i]["task"],data[a][i]["page"]) for a in arms})==1
        assert data[arms[0]][i]["page"]
    tasks=np.array([data[arms[0]][i]["task"] for i in idx])
    scores={a:np.array([int(data[a][i]["correct"]) for i in idx]) for a in arms}
    return idx,tasks,scores


def paths(data,arms):
    ids,t,y=aligned(data,arms)
    names=list(zip(arms,arms[1:]))
    series=np.array([y[a] for a in arms])
    turns=(np.diff(series,axis=0)!=0).sum(axis=0)
    start,end=arms[0],arms[-1]
    flips={}
    for j,(a,b) in enumerate(names):
        d=y[b]-y[a]
        transitions={}
        for k in (-1,1):
            tag="lost" if k<0 else "gained"
            hit=(d==k)
            transitions[tag]=dict(n=int(hit.sum()),sole_change=int((hit&(turns==1)).sum()),
                                  last_change=int((hit&(np.all(series[j+1:]==y[b],axis=0))).sum()))
        flips[a+b]=dict(**weighted(t,d),**transitions)
    total=weighted(t,y[end]-y[start])
    assert abs(total["change"]-sum(x["change"] for x in flips.values()))<1.e-10
    return dict(steps=flips,net=total,matched=len(ids),
                unchanged=int((turns==0).sum()),multiple_changes=int((turns>=2).sum()),
                transient=int(((turns>=2)&(y[start]==y[end])).sum()))


def factor(data):
    idx,t,y=aligned(data,"AXYB")
    report={k:weighted(t,sum(v*y[a] for a,v in weights.items())) for k,weights in VENDOR.items()}
    assert abs(report["projection_two_orders"]["change"]+report["experts_two_orders"]["change"]
               -report["A_to_B"]["change"])<1e-10
    report["matched"]=len(idx)
    report["patterns"]={k:{} for k in DOMAINS}
    for j,d in enumerate(t):
        pattern="".join(str(y[a][j]) for a in "AXYB")
        row=report["patterns"][d]
        row[pattern]=row.get(pattern,0)+1
    return report


def full_factor(data,by_mask="AHOXYJKB",terms=("qkv_input_norm","o","expert")):
    # Bits 1, 2, 4 switch three matched groups in a fixed order.
    assert len(by_mask)==len(set(by_mask))==8 and len(terms)==3
    idx,t,y=aligned(data,by_mask)
    effects={k:np.zeros(len(idx)) for k in terms}
    direct,interactions={},{}
    for order in permutations(range(3)):
        mask=0
        for j in order:
            nxt=mask+(1<<j)
            effects[terms[j]]+=(y[by_mask[nxt]]-y[by_mask[mask]])/6.
            mask=nxt
    for j,k in enumerate(terms):
        bit=1<<j
        comparisons={}
        for m in range(8):
            if m&bit:
                continue
            a,b=by_mask[m],by_mask[m+bit]
            comparisons[a+b]=compare(t,y[a],y[b])
        direct[k]=comparisons
    for m in (3,5,6,7):
        # Difference of differences with other groups in their BF16 state.
        d=sum((-1)**(m.bit_count()-r.bit_count())*y[by_mask[r]] for r in range(m+1) if r&m==r)
        interactions["+".join(terms[j] for j in range(3) if m & (1<<j))]=weighted(t,d)
    assert np.allclose(sum(effects.values()),y[by_mask[-1]]-y[by_mask[0]])
    return dict(n=len(idx),by_mask=by_mask,conditional=direct,interactions=interactions,
                permutation_average={k:weighted(t,v) for k,v in effects.items()})


def run(data):
    report={"counts":{k:len(v) for k,v in data.items()},"steps":{}}
    for a,b in ORDER:
        if a not in data or b not in data:
            continue
        ids,t,y=aligned(data,a+b)
        if len(set(t))<3:
            continue
        comp=compare(t,y[a],y[b])
        comp["n"]=len(ids)
        comp["lost"]=sum(x["lost"] for x in comp["by_domain"].values())
        comp["gained"]=sum(x["gained"] for x in comp["by_domain"].values())
        aux={k:np.array([float(data[k][i]["aux"]) for i in ids]) for k in (a,b)}
        comp["aux_delta"] = {
            d: float((aux[b]-aux[a])[t==d].mean()) for d in DOMAINS}
        report["steps"][a+b]=comp
    if set("AXYB") <= set(data):
        report["native_factor"]=factor(data)
    if set("AHOXYJKB")<=set(data):
        report["three_factors"]=full_factor(data)
    if set("AhHKkB")<=set(data):
        idx,t,y=aligned(data,"AhHKkB")
        # Downstream paths see both conditioned quantization effects, with
        # cancellation preserved rather than averaging marginal error rates.
        weight=(y["h"]-y["A"]+y["k"]-y["K"])/2
        activation=(y["H"]-y["h"]+y["B"]-y["k"])/2
        joined=(y["H"]-y["A"]+y["B"]-y["K"])/2
        assert np.array_equal(weight+activation,joined)
        report["qkv_recovery"]=dict(n=len(idx),weights_gain_and_bf16_cast=weighted(t,weight),
            activation_and_int8_implementation=weighted(t,activation),combined=weighted(t,joined))
    if set("PILGVSWQ")<=set(data):
        report["representations"]=full_factor(data,"PILGVSWQ",("q","k","v"))
    if set("NnFUCBEZ")<=set(data):
        ids,t,y=aligned(data,"NnFUCBEZ")
        native=y["n"]-y["N"]
        stay=(y["B"]==1)&(y["C"]==0)&(y["F"]==0)
        report["norm_conditions"]=dict(
            vendor=weighted(t,native),mixed=weighted(t,y["U"]-y["F"]),
            all_fp16_pv=weighted(t,y["Z"]-y["E"]),
            mixed_minus_vendor=weighted(t,(y["U"]-y["F"])-native),
            floating_minus_vendor=weighted(t,(y["Z"]-y["E"])-native),
            upstream_loss_cases=int(stay.sum()),
            recovered_in_n=int(y["n"][stay].sum()),
            recovered_in_U=int(y["U"][stay].sum()),
            matched=len(ids))
    if set("NMmC")<=set(data):
        idx,t,y=aligned(data,"NMmC")
        f=weighted(t,((y["M"]-y["N"])+(y["C"]-y["m"]))/2)
        g=weighted(t,((y["m"]-y["N"])+(y["C"]-y["M"]))/2)
        h=weighted(t,y["C"]+y["N"]-y["M"]-y["m"])
        assert abs(f["change"]+g["change"]-weighted(t,y["C"]-y["N"])["change"])<1e-10
        report["upstream_orders"]=dict(projections=f,experts=g,interaction=h)
    for path in ("AhH","KkB","BNmC","BNMCPVQDEF","BNMC","BCPVQDEF","BCPVQEF","BCPEF","BEF"):
        if set(path)<=set(data):
            report[path]=paths(data,path)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    result=run(load(args.folder))
    (args.folder/"attribution.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode("utf-8"))
    for name,rec in result["steps"].items():
        print(name,rec["n"],"lost",rec["lost"],"gained",rec["gained"],
              "delta pp %.3f [%.3f, %.3f]"%tuple(100*n for n in [rec["change"],*rec["ci"]]))


if __name__=="__main__":
    main()
