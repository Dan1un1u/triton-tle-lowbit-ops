"""Combine only within-arm measurements and compare numeric and hardware limits separately."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import math
import numpy as np


def arithmetic(root):
    results={}
    for domain in ("base","repeat","tables"):
        merged={}
        src={}
        for i in range(3):
            path=root/"resolution"/(domain+f"-{i}.json")
            data=json.loads(path.read_bytes())
            src[path.name]=sha256(path.read_bytes()).hexdigest()
            assert data["counts"]==[4,8,16,24] and data["banks"]==12
            assert data["rank"]==i and data["workers"]==3
            assert set(map(int,data["rows"]))==set(range(96+i,192,3))
            merged.update(data["rows"])
        assert len(merged)==96
        previous=root/"rowgauge"/(domain+".json")
        src["reference"]=sha256(previous.read_bytes()).hexdigest()
        ref=json.loads(previous.read_bytes())["rows"]
        tags=sorted(merged["96"]["err"])
        assert len(tags)==34
        for i,entry in merged.items():
            r=ref[i]
            assert entry["rows"]==r["rows"] and entry["banks"]==r["banks"]
            assert math.isclose(r["energy"],entry["energy"],rel_tol=2.e-5)
            for name,base in (("w64_b127_p0","normal"),("w1_b127_p0","panel_per_row")):
                assert np.allclose(r["error"][base],entry["err"][name],atol=3.e-9,rtol=6.e-4),(i,name)
        items=[merged[str(i)] for i in range(96,192)]
        denom=np.array([r["energy"] for r in items])[:,None]
        assert np.all(np.isfinite(denom)&(denom>0))
        count=sum(r["rows"] for r in items)
        rec=results[domain]=dict(source=src,counts=[4,8,16,24],rows=count,
                   layers=len(items),groups=sum(v["banks"] for v in items),levels={})
        for tag in tags:
            err=np.asarray([v["err"][tag] for v in items])
            lost=np.asarray([v["missed_mass"][tag] for v in items]).sum(0)/count
            relative=np.sqrt(err/denom)
            assert np.isfinite(relative).all() and (lost>=0).all() and (lost<=1.).all()
            rec["levels"][tag]=dict(pooled=np.sqrt(err.sum(0)/denom.sum()).tolist(),
                    max_layer=relative.max(0).tolist(),at_least_one_percent=(relative>=.01).sum(0).tolist(),
                    mean_missing_mass=lost.tolist())
    return results


def clocks(path):
    r=json.loads(path.read_bytes())
    assert r["iterations"]==32 and r["samples"]==9
    assert set(r["results"])=={"144","191"}
    for layer,data in r["results"].items():
        assert len(data)==21
        for key,j in data.items():
            assert key==str(j["rows"])+"_"+str(j["arm"])
            assert j["rows"]*j["groups"]==64
            if not j["ok"]:
                assert "cycles" not in j
                continue
            assert j["check"] and len(j["check"])==2 and max(t["l2"] for t in j["check"])<1.e-4
            assert len(j["medians"])==9 and min(j["medians"])>0
            assert j["cycles"]==median(j["medians"])
        assert data["64_0"]["ok"] and data["64_2"]["ok"]
    r["source"]=sha256(path.read_bytes()).hexdigest()
    return r


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--numerical-only",action="store_true")
    a=p.parse_args()
    res=dict(numerical=arithmetic(a.root))
    if not a.numerical_only:
        res["service"]=clocks(a.root/"widthCeil/matrix-width.json")
    a.out.write_bytes((json.dumps(res,allow_nan=False,indent=2)+"\n").encode())
    for domain,v in res["numerical"].items():
        print(domain,v["rows"],v["levels"]["w64_b127_p0"]["pooled"][-1])
