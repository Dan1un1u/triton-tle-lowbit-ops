"""Targeted M/N mechanism panel; never a population effect."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from decompose import aligned,load


def select(root):
    d=load(root)
    ids,t,y=aligned(d,"BCEF")
    assert ids==list(range(384))
    changed={i for i in ids if y["B"][i]!=y["C"][i]}
    important={i for i in ids if y["B"][i]!=y["F"][i]}
    # Cover the union, with a deterministic same-slot control for each slot.
    wanted=changed|important
    size=max(16,max(Counter(i%4 for i in wanted).values())+1)
    def key(i):
        return (i not in wanted,hashlib.sha256(f"p800-BC-{i}".encode()).digest())
    slots=[sorted(ids[j::4],key=key)[:size] for j in range(4)]
    selected=[i for unit in zip(*slots) for i in unit]
    assert all(i%4==j%4 for j,i in enumerate(selected))
    assert wanted<=set(selected)
    return selected


def summarize(diag,subset,ids):
    d=load(diag)
    extra=load(subset)
    assert ids==select(diag)
    data={k:d[k] for k in "BCEF"}
    for arm in "NM":
        assert sorted(extra[arm]) in (sorted(ids),list(range(384)))
        data[arm]={i:extra[arm][i] for i in ids}
    order,tasks,y=aligned(data,"BNMCEF")
    assert order==sorted(ids)
    rows=[]
    for j,i in enumerate(order):
        label="".join(str(y[k][j]) for k in "BNMCEF")
        changes=[a+b for a,b in ("BN","NM","MC") if y[a][j]!=y[b][j]]
        rows.append(dict(case=i,task=str(tasks[j]),pattern=label,bc=label[0]!=label[3],
                         bf=label[0]!=label[5],steps=changes))
    cases=[r for r in rows if r["bc"]]
    assert {r["case"] for r in cases}=={i for i in d["B"] if d["B"][i]["correct"]!=d["C"][i]["correct"]}
    def stats(records):
        return dict(n=len(records),single=dict(Counter(r["steps"][0] for r in records if len(r["steps"])==1)),
                    multiple=sum(len(r["steps"])>1 for r in records))
    return dict(status="selected_mechanism_cases_only",order="BNMCEF",selected=len(ids),observations=rows,
                all_BC_flips=stats(cases),
                persistent_losses=stats([r for r in cases if r["bf"] and r["pattern"][0]=="1"]),
                persistent_gains=stats([r for r in cases if r["bf"] and r["pattern"][0]=="0"]),
                other=stats([r for r in rows if not r["bc"]]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("diagnostic",type=Path)
    p.add_argument("ids",type=Path)
    p.add_argument("--replay",nargs=2,type=Path,metavar=("SUBSET","OUTPUT"))
    a=p.parse_args()
    if a.replay:
        subset,out=a.replay
        results=summarize(a.diagnostic,subset,json.loads(a.ids.read_bytes()))
        out.write_bytes((json.dumps(results,indent=2)+"\n").encode())
        print({k:v for k,v in results.items() if k!="observations"})
    else:
        ids=select(a.diagnostic)
        a.ids.write_bytes((json.dumps(ids)+"\n").encode())
        print("CASES",len(ids))
