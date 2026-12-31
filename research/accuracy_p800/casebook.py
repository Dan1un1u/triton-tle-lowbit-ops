"""Per-prompt transitions. A change along a path is conditional on the order."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from decompose import load,aligned
from decision import forks
from stats import DOMAINS

ALPHABET = "AhHOXYJKkBNnMmCPILGVSWQDEFRTZUr"


def per_case(data,div,idx,arms):
    domain={data[a][idx]["task"] for a in arms}
    assert len(domain)==1
    y={a:int(data[a][idx]["correct"]) for a in arms}
    steps=[a+b for a,b in zip(arms,arms[1:]) if y[a]!=y[b]]
    where=[div[(idx,"".join(sorted(edge)))] for edge in steps]
    assert all(early and j>=0 for j,early in where)
    changes=[("win_" if y[t] else "lose_")+s+t for s,t in steps]
    return dict(case=idx,task=domain.pop(),pattern="".join(str(y[a]) for a in arms),
                win=y[arms[-1]]-y[arms[0]],flips=len(steps),steps=" ".join(changes),
                first_idx=" ".join(str(f) for f,_ in where),
                unique=steps[0] if len(steps)==1 else "",last=steps[-1] if steps else "")


def aggregate(rows):
    done=dict(n=len(rows),unchanged=sum(x["flips"]==0 for x in rows))
    for tag,b in (("lost",-1),("gained",1),("canceled",0)):
        items=[x for x in rows if x["win"]==b and x["flips"]>0]
        done[tag]=dict(n=len(items),sole=dict(Counter(x["unique"] for x in items if x["unique"])),
                       last=dict(Counter(x["last"] for x in items)),multiple=sum(x["flips"]>1 for x in items))
    return done


def case_filename(sequence):
    # M and m are distinct interventions even on case-insensitive filesystems.
    suffix={"BNMC":"-projection-first","BNmC":"-experts-first"}
    return sequence+suffix.get(sequence,"")+".csv"


def csvfile(p,rows):
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def generate(folder,path):
    data,div=load(folder),forks(folder)
    path.mkdir()
    all_arms=[a for a in ALPHABET if a in data]
    assert set(all_arms)==set(data)
    cases=sorted(set().union(*(set(v) for v in data.values())))
    table=[]
    for i in cases:
        values=[s[i] for s in data.values() if i in s]
        assert len({(r["task"],r["page"],r["input_sha256"]) for r in values})==1
        table.append(dict(case=i,task=values[0]["task"],
                          **{a:data[a].get(i,{}).get("correct","") for a in all_arms}))
    csvfile(path/"by_case.csv",table)
    doc={}
    used={"by_case.csv"}
    for sequence in ("ABF","BEF","BCF","BCPEF","BCPVQEF","BCPVQDEF","BNn","BNmC","BNMC","BNMCPVQDEF","EFr",
                     "AhH","KkB","EFT","AHXB","AHJB","AOXB","AOKB","AYJB","AYKB","PGQ","PVQ",
                     "PIGQ","PISQ","PLGQ","PLWQ","PVSQ","PVWQ","EFUZ"):
        if not set(sequence)<=set(all_arms):
            continue
        ids,_,_=aligned(data,sequence)
        rows=[per_case(data,div,i,sequence) for i in ids]
        for r in rows:
            assert r["flips"]%2==abs(r["win"])
        file=case_filename(sequence)
        if file.casefold() in used:
            raise ValueError("case-insensitive output name collision: "+file)
        used.add(file.casefold())
        csvfile(path/file,rows)
        doc[sequence]=dict(all_tasks=aggregate(rows),**{
            name:aggregate([r for r in rows if r["task"]==name]) for name in DOMAINS})
    (path/"transitions.json").write_bytes((json.dumps(doc,indent=2)+"\n").encode())
    return doc


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    for k,d in generate(a.panel,a.out).items():
        print(k,d["all_tasks"])
