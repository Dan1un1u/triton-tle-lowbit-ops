"""Revisit discordant E/F cases under all four physical page orders.

This selected panel is not a quality estimate. Excluding the original EM
flips from it or pooling repeated rows into the blind score is prohibited.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

from export import load, dump, first


def split(src):
    d = load(src/"results/study.json")
    assert d["completed"] and d["config"]["panel"]=="diagnostic"
    assert set(d["config"]["arms"])==set("EF") and d["config"]["pages"]
    return {(x["case"],x["phase"],x["arm"]):x for x in d["samples"]}


def review(x,y):
    assert x["input_hash"] == y["input_hash"] and x["page"] == y["page"]
    k = first(x["ids"],y["ids"])
    by_eos = 0<=k<=min(x["score"]["response_tokens"],y["score"]["response_tokens"])
    inc = int(x["score"]["correct"]) - int(y["score"]["correct"])
    assert not inc or by_eos
    return dict(task=x["domain"],first=k,pre_eos=by_eos,benefit_E=inc,
                e=int(x["score"]["correct"]),f=int(y["score"]["correct"]))


def select(src,dest):
    data = split(src)
    dest.mkdir()
    pools=defaultdict(list)
    rows=[]
    for i in range(384):
        item=review(data[i,"main","E"],data[i,"main","F"])
        rows.append(item)
        j = (0 if item["benefit_E"] else 1 if item["pre_eos"] else
             2 if item["first"]>=0 else 3)
        pools[i%4,j].append(i)
    cap=max(8,max(len(pools[s,0]) for s in range(4)))
    rand=random.Random(291229)
    chosen=[]
    for s in range(4):
        ranked=[]
        for j in range(4):
            vector=pools[s,j].copy()
            rand.shuffle(vector)
            ranked.extend(vector)
        chosen.append(ranked[:cap])
    ids=[i for group in zip(*chosen,strict=True) for i in group]
    assert all(k%4==i%4 for i,k in enumerate(ids))
    flips=[i for i,x in enumerate(rows) if x["benefit_E"]]
    assert set(flips)<=set(ids)
    dump(dest/"ids.json",ids)
    dump(dest/"flips.json",flips)
    dump(dest/"selection.json",{i:rows[i] for i in ids})
    print("CASES",len(ids),"FLIPS",flips,"slots",cap,flush=True)


def assess(src,second,selection,output):
    assert not output.exists()
    release,sample=split(src),split(second)
    chosen=load(selection/"ids.json")
    out={}
    counts=Counter()
    for i in chosen:
        old=review(release[i,"main","E"],release[i,"main","F"])
        assert old==load(selection/"selection.json")[str(i)]
        x = {}
        for phase in ["main","repeat","rotate","rot2","rot3"]:
            x[phase]=review(sample[i,phase,"E"],sample[i,phase,"F"])
        for arm in "EF":
            v=release[i,"main",arm]
            for phase in ["main","repeat"]:
                w=sample[i,phase,arm]
                assert v["page"]==w["page"]
                counts["same_slot_runs"]+=1
                counts["ids_changed"]+=int(v["ids"]!=w["ids"])
                counts["correct_changed"]+=int(v["score"]["correct"]!=w["score"]["correct"])
            assert len({sample[i,h,arm]["page"] for h in x})==4
        directions=[x[h]["benefit_E"] for h in ("main","rotate","rot2","rot3")]
        if old["benefit_E"]:
            counts["initial_flips"]+=1
            counts["confirms_all"]+=int(directions==[old["benefit_E"]]*4)
            counts["confirms_most"]+=int(directions.count(old["benefit_E"])>=3)
            counts["reversed"]+=int(-old["benefit_E"] in directions)
        out[i]=dict(original=old,reruns=x,directions=directions)
    dump(output,dict(n=len(chosen),checks=dict(counts),cases=out))
    print(dict(counts))


if __name__=="__main__":
    parse=argparse.ArgumentParser(description=__doc__)
    parse.add_argument("source",type=Path)
    parse.add_argument("selection",type=Path)
    parse.add_argument("--check",nargs=2,type=Path,metavar=("RETEST","OUTPUT"))
    args=parse.parse_args()
    if args.check:
        assess(args.source,args.check[0],args.selection,args.check[1])
    else:
        select(args.source,args.selection)
