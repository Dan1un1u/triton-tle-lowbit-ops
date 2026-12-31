"""Device page phase as a paired factor, separate from the primary study.

One question is the resampling unit. No clock from this auxiliary sweep is
used for a speed claim. Only redacted requests and first-fork IDs are read.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from analyse import as_rows
from decompose import load, weighted
from export import BINARIES
from dev_panel import ids
from package_results import check_files, save
from stats import compare


def effect(task, y):
    """Arrays are ordered as E, F, E after rotation, F after rotation."""
    assert y.shape == (4, len(task)) and np.isin(y,[0,1]).all()
    e,f,x,z=y.astype(int)
    original=f-e
    rotated=z-x
    return dict(primary=compare(task,e,f),shifted=compare(task,x,z),
                phase_on_E=compare(task,e,x),phase_on_F=compare(task,f,z),
                mixed_page_E_old_F_new=compare(task,e,z),
                mixed_page_E_new_F_old=compare(task,x,f),
                interaction=weighted(task,rotated-original),
                average=weighted(task,(original+rotated)/2),
                direction_counts={str(i):{str(j):int(((original==i)&(rotated==j)).sum())
                                           for j in (-1,0,1)} for i in (-1,0,1)})


def compare_outputs(a,b,forks):
    assert set(a)==set(b)==set(forks)
    counts=Counter()
    for i,x in a.items():
        y=b[i]
        assert (x["task"],x["input_sha256"])==(y["task"],y["input_sha256"])
        different=x["output_sha256"]!=y["output_sha256"]
        flip=x["correct"]!=y["correct"]
        first=int(forks[i]["first"])
        before=0<=first<=min(int(x["before_eos"]),int(y["before_eos"]))
        assert different==(first!=-1) and -1<=first<128
        assert int(forks[i]["by_eos"])==int(before)
        assert (x["page"]==y["page"])==(forks[i]["page_equal"]=="True")
        assert before or not flip
        counts.update(dict(n=1, different=int(different), first=int(first==0),
                           by_eos=int(before), em_changed=int(flip)))
    return dict(counts)


def summarize(source, diag):
    check_files(source)
    manifest=json.loads((source/"runs.json").read_bytes())
    assert manifest["same_physical_device"]
    run,=manifest["runs"].values()
    assert run["vllm"]=="0.20.0" and run["graph"]=="FULL_DECODE_ONLY"
    assert run["audited_layers"]==48 and run["binaries"]==BINARIES
    cfg=run["config"]
    assert cfg["arms"]=="EF" and cfg["pages"] and not cfg["repeat"] and not cfg["all_pages"]
    order=ids()
    assert cfg["panel"]=="diagnostic" and len(run["preheat"])==8 and cfg["rotate"]==12
    assert cfg["indices"]==order and run["n"]==192
    base=load(diag)
    anchor,=(item for item in json.loads((diag/"runs.json").read_bytes())["runs"].values()
             if item["config"]["arms"]=="EF")
    assert cfg["dataset"]==anchor["config"]["dataset"]
    assert anchor["signatures"]==run["signatures"] and anchor["binaries"]==run["binaries"]
    rows=as_rows(source/"requests.csv")
    assert len(rows)==192
    phases={"main":"", "rotate":".rotate"}
    panel={a+p:{} for p in phases.values() for a in "EF"}
    slots={}
    same={}
    for seq,r in enumerate(rows):
        i=int(r["case"])
        p=phases[r["phase"]]
        arm=r["arm"]
        assert seq==int(r["seq"]) and order.index(i)//4==seq//16
        assert ((seq%16)>=8)==bool(p)
        slot=int(r["slot"])
        assert slot==seq%4==(i-int(bool(p)))%4
        assert r["page"]==slots.setdefault(slot,r["page"])
        other=base[arm][i]
        assert int(r["replays"])==127 and r["table"]==dict(E="24",F="29")[arm]
        assert (other["page"]==r["page"])==(not p)
        assert r["input_sha256"]==other["input_sha256"] and r["task"]==other["task"]
        if not p:
            key=arm
            if key not in same:
                same[key]=dict(n=0, token_changes=[], em_changes=[])
            same[key]["n"]+=1
            if r["output_sha256"]!=other["output_sha256"]:
                same[key]["token_changes"].append(i)
            if r["correct"]!=other["correct"]:
                same[key]["em_changes"].append(i)
        assert i not in panel[arm+p]
        panel[arm+p][i]=r
    assert len(set(slots.values()))==4
    for arm,values in panel.items():
        assert sorted(values)==sorted(order)
    for phase in phases.values():
        e,f=(panel[name+phase] for name in "EF")
        for start in range(0,48,4):
            distances=Counter(int(e[i]["seq"])-int(f[i]["seq"]) for i in order[start:start+4])
            assert distances=={-4:2,4:2}
    diff=as_rows(source/"forks.csv")
    assert len(diff)==192
    dec={}
    for a,b in (("E","F"),("E.rotate","F.rotate"),("E","E.rotate"),("F","F.rotate")):
        sub={int(r["case"]):r for r in diff if (r["left"],r["right"])==(a,b)}
        dec[a+"->"+b]=compare_outputs(panel[a],panel[b],sub)
    dom=np.array([panel["E"][i]["task"] for i in order])
    assert Counter(dom)==dict(hotpot=16,squad=16,lookup=16)
    y=np.array([[int(panel[a][i]["correct"]) for i in order]
                for a in ("E","F","E.rotate","F.rotate")])
    return dict(cross_run=same,sequence=dec,quality=effect(dom,y))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("diagnosis",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    assert __debug__ and not args.destination.exists()
    result=summarize(args.source,args.diagnosis)
    args.destination.mkdir(parents=True)
    for name in ("requests.csv","forks.csv","runs.json"):
        shutil.copyfile(args.source/name,args.destination/name)
    save(args.destination/"paired.json",result)
    print(result["cross_run"],result["sequence"])
    for key,contrast in result["quality"].items():
        print(key,contrast["change"] if "change" in contrast else contrast)


if __name__=="__main__":
    main()
