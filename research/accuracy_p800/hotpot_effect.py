"""Exploratory subgroups only, no multiple-testing claims."""
import argparse
import json
from pathlib import Path

import numpy as np
from decompose import aligned,load
from lookup_effect import interval_cluster
from stats import mcnemar


def assess(metadata, data):
    order,tasks,y=aligned(data,sorted(data))
    assert sorted(int(k) for k in metadata)==[i for i,t in zip(order,tasks) if t=="hotpot"]
    for i in metadata:
        assert metadata[i]["input_sha256"]==data["A"][int(i)]["input_sha256"]
    rows=[]
    for key,values in (("all",["all"]),("kind",["bridge","comparison"]),("form",["span","binary"]),
                       ("halves",["early","split","late"])):
        for value in values:
            mask=[j for j,(i,t) in enumerate(zip(order,tasks)) if t=="hotpot"
                  and (key=="all" or metadata[str(i)][key]==value)]
            if not mask:
                continue
            record=dict(dimension=key,cell=value,n=len(mask),arms={},contrasts={})
            for a in data:
                f1=[float(data[a][order[j]]["aux"]) for j in mask]
                record["arms"][a]=dict(em=int(y[a][mask].sum()),f1=float(np.mean(f1)))
            for a,b in ("AB","AH","BC","CP","PE","BF","AF","EF","FU","ZU","VQ","DE","FR"):
                if a not in y or b not in y:
                    continue
                diff=y[b][mask]-y[a][mask]
                lost,gained=(int((diff==v).sum()) for v in (-1,1))
                record["contrasts"][a+b]=dict(lost=lost,gained=gained,exact=mcnemar(lost,gained),
                                             **interval_cluster(diff))
            rows.append(record)
    assert all(sum(r["n"] for r in rows if r["dimension"]==d)==len(metadata)
               for d in ("all","form","kind","halves"))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("records","panel","destination"):
        p.add_argument(k,type=Path)
    o=p.parse_args()
    table=assess(json.loads(o.records.read_bytes()),load(o.panel))
    o.destination.write_bytes((json.dumps(table,indent=2,allow_nan=False)+"\n").encode())
    for r in table:
        print(r["cell"],r["n"],{k:r["arms"][k]["em"] for k in "ABEF"},
              {k:(v["lost"],v["gained"]) for k,v in r["contrasts"].items() if k in ("AB","BF","EF")})
