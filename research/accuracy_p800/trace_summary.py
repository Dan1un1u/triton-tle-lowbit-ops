"""Collapse untimed layer replay evidence and cross-check natural forks."""
import argparse
import csv
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from casebook import csvfile
from decision import forks
from decompose import load


def dist(values):
    v=np.array([x for x in values if x is not None],dtype=float)
    assert v.size and np.isfinite(v).all()
    return dict(n=len(v),median=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(v.max()))


def layer_stats(observations,tail):
    rows=[o["tail"] if tail else o for o in observations]
    out={name:dist([x[name] for x in rows]) for name in sorted(set.intersection(*(set(x) for x in rows)))
         if name not in ("routes","tail") and any(x[name] is not None for x in rows)}
    routes=Counter()
    for x in rows:
        routes.update({k:v for k,v in x["routes"].items() if k!="weights_l2"})
    routes["change_rate"]=routes["changed"]/routes["count"]
    for name,den,num in (("tight","small_margin","small_margin_changed"),("other","count","changed")):
        total=routes[den]-(routes["small_margin"] if name=="other" else 0)
        changed=routes[num]-(routes["small_margin_changed"] if name=="other" else 0)
        routes[name+"_rate"]=changed/total if total else None
    out["routes"]=dict(routes)
    out["routed_weights"]=dist([x["routes"]["weights_l2"] for x in rows])
    return out


def crosscheck(raw,records,values):
    results=[]
    for x in values:
        l,r=x["labels"]
        i=x["case"]
        t=x["logits"]
        index,live=raw[i,"".join(sorted(l+r))]
        first=t["first"]
        probe=first["index"] if first else -1
        assert x["reference"]==l
        assert len(t["gap_series"])==128
        # An intervention or non-determinism can move the first fork. Report any mismatch.
        left,right=(records[k][i] for k in (l,r))
        assert x["task"]==left["task"]==right["task"] and left["page"]==right["page"]
        results.append(dict(case=i,task=x["task"],reference=l,candidate=r,first_natural=index,
                            first_forced=probe,same_first=int(index==probe),pre_eos=live,
                            left_gap=first["gap_left"] if first else None,
                            right_gap=first["gap_right"] if first else None,
                            l2_at_first=first["l2"] if first else None,l2_prefill=t["prefill"]["l2"],
                            gap0=t["prefill"]["gap_left"],gap0_right=t["prefill"]["gap_right"],
                            em_change=int(right["correct"])-int(left["correct"])))
    return sorted(results,key=lambda item:item["case"])


def predictions(values,table):
    active=[r for r in table if r["pre_eos"] and r["same_first"]]
    flip=[r for r in active if r["em_change"]]
    clean=[x for x in table if not x["pre_eos"] and x["same_first"]]
    assert sum(x["em_change"]!=0 for x in clean)==0
    report=dict(n=len(table),unreproduced_first=[r["case"] for r in table if not r["same_first"]],
                live=len(active),same_until_eos=len(clean),changed_em=len(flip),
                at_zero=sum(x["first_natural"]==0 for x in active))
    for name,rows in (("live",active),("flip",flip)):
        if rows:
            report[name+"_fork"]={k:dist([x[k] for x in rows]) for k in ("left_gap","right_gap","l2_at_first")}
            report[name+"_ties"]=sum(x["left_gap"]==0 or x["right_gap"]==0 for x in rows)
    # Only outcomes until and including first difference use identical natural prefixes.
    by_case={r["case"]:r for r in table if r["same_first"]}
    same,different=[],[]
    for x in values:
        rec=by_case.get(x["case"])
        if rec is None:
            continue
        end=min(x["logits"]["prefix"],rec["first_forced"]+1 if rec["first_forced"]>=0 else 128)
        for gap,_,split in x["logits"]["gap_series"][:end]:
            (different if split else same).append(gap)
    if same:
        report["unchanged_choice_gap"]=dist(same)
    if different:
        report["changed_choice_gap"]=dist(different)
    return report


def gather(natural,source,out):
    out.mkdir()
    records=load(natural)
    div=forks(natural)
    groups=defaultdict(list)
    for path in sorted(source.glob("*.json")):
        x=json.loads(path.read_bytes())
        groups[x["labels"]+("_local" if x["matched"] else "")].append(x)
    assert groups
    for name,values in groups.items():
        assert len({v["case"] for v in values})==len(values)
        indices=sorted({int(k) for v in values for k in v["layers"]})
        result=dict(count=len(values),layer_numbers=indices)
        if not name.endswith("_local"):
            table=crosscheck(div,records,values)
            result["predictions"]=predictions(values,table)
            csvfile(out/(name+".csv"),table)
            print(name,result["predictions"]["live"],result["predictions"]["unreproduced_first"])
        ordered=defaultdict(list)
        for v in values:
            assert set(map(int,v["layers"]))==set(indices)
            for i in indices:
                ordered[i].append(v["layers"][str(i)])
        for key,tail in (("all",False),("tail",True)):
            result[key]=dict(by_layer={i:layer_stats(ordered[i],tail) for i in indices},
                             pooled=layer_stats([v for i in indices for v in ordered[i]],tail))
        (out/(name+".json")).write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())


def pack(sources,dest):
    """Keep aggregate quantiles, individual fork evidence and layer medians only."""
    dest.mkdir()
    layers,paths,summary=[],[],{}
    for folder in sources:
        for p in sorted(folder.glob("*.csv")):
            with p.open(newline="") as f:
                paths.extend(csv.DictReader(f))
        for p in sorted(folder.glob("*.json")):
            k=p.stem
            assert k not in summary
            v=json.loads(p.read_bytes())
            summary[k]={x:y for x,y in v.items() if x not in ("all","tail")}
            for scope in ("all","tail"):
                summary[k][scope]=v[scope]["pooled"]
                for layer,rec in v[scope]["by_layer"].items():
                    out=dict(labels=k,scope=scope,layer=int(layer))
                    out.update({field:dist["median"] for field,dist in rec.items() if field!="routes"})
                    out.update(rec["routes"])
                    layers.append(out)
    fields=list(dict.fromkeys(k for row in layers for k in row))
    csvfile(dest/"layer_medians.csv",[{k:r.get(k,"") for k in fields} for r in layers])
    csvfile(dest/"forks.csv",paths)
    (dest/"aggregate.json").write_bytes((json.dumps(summary,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for s in ("natural","source","out"):
        p.add_argument(s,type=Path)
    a=p.parse_args()
    gather(a.natural,a.source,a.out)
