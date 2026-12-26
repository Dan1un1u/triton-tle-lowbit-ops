"""Verify dual cycles, feasibility residuals, and same-input normal PV controls."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from scale_cycles import CAP, EPS, MASS, MODES

DOMAINS=("base","repeat","tables")


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def check_proof(item):
    edges=item["edges"]
    assert 2<=len(edges)<=24 and len({e[0] for e in edges})==len(edges)
    assert all(0<=a<24 and 0<=r<64 and b==next_e[0] and x>0 and y>0
               for (a,b,r,x,y),next_e in zip(edges,edges[1:]+edges[:1]))
    value=sum(math.log2(x/y) for a,b,r,x,y in edges)/len(edges)
    assert value>CAP+EPS and abs(value-item["mean"])<EPS
    assert item["rectangle"]<=value+EPS
    assert item["category"]==("long" if item["rectangle"]<CAP-EPS else "short")
    assert item["category"]!="long" or len(edges)>2


def summarize(rows,control):
    assert [r["index"] for r in rows]==list(range(96,192))
    assert all(len(r["source"])==64 for r in rows)
    n=sum(r["banks"] for r in rows)
    count=sum(r["rows"] for r in rows)
    assert (n,count)==(control["banks"],control["rows"])
    energy=np.array([r["energy"] for r in rows])
    assert np.isfinite(energy).all() and (energy>0).all()
    reports={}
    for m in MODES:
        losses=np.array([r["loss"][m] for r in rows])
        assert np.isfinite(losses).all() and (losses>=0).all()
        reports[m]=dict(energy_l2=float(np.sqrt(losses.sum()/energy.sum())),
                        worst=float(np.sqrt((losses/energy).max())),
                        over1=int((losses>=.0001*energy).sum()),
                        vanished=sum(r["drops"][m] for r in rows),
                        absent_mass=sum(r["erased"][m] for r in rows)/count)
    reference=control["by_panels"]["24"]
    for k,v in reports["normal"].items():
        assert math.isclose(v,reference["methods"]["normal"][k],rel_tol=2.e-5,abs_tol=1.e-10),(k,v)
    totals=[]
    for i,tau in enumerate(MASS):
        group=[r["stats"][i] for r in rows]
        lengths=sum((Counter(g["length"]) for g in group),Counter())
        t=dict(tau=tau,length=dict(sorted(lengths.items())),max_bound=max(g["max_bound"] for g in group),
               min_bound=min(g["min_bound"] for g in group))
        for key in ("impossible","threshold","rectangle","long","verified"):
            t[key]=sum(g[key] for g in group)
        assert 0<=t["long"]<=t["impossible"]<=n and t["rectangle"]<=t["impossible"]
        assert sum(lengths.values())==t["impossible"] and t["verified"]==n
        assert all(2<=int(k)<=24 for k in lengths)
        assert t["threshold"]+t["impossible"]<=n
        if i:
            assert t["impossible"]<=totals[-1]["impossible"]
        else:
            assert t["rectangle"]>=reference["affected_banks"]
            assert t["impossible"]<=reports["minimax"]["vanished"]
        totals.append(t)
    return dict(banks=n,rows=count,numerical=reports,conditions=totals)


def verify(data,prior):
    assert set(data["domains"])==set(DOMAINS)
    for name,domain in data["domains"].items():
        assert domain["prior"]==prior[name]["source"]
        assert domain["summary"]==summarize(domain["rows"],prior[name])
        for item in domain["examples"]:
            check_proof(item)
            rec=domain["rows"][item["layer"]-96]
            assert item["bank"]<rec["banks"] and item["index"]<len(MASS)
            assert item["mean"]<=rec["stats"][item["index"]]["max_bound"]+EPS


def compress(row,ref,examples):
    assert math.isclose(row["energy"],ref["energy"],rel_tol=1.e-9)
    assert row["rows"]==ref["rows"] and len(row["bounds"])==ref["banks"]
    assert row["drops"]["normal"]==ref["vanished"]["normal"][-1]
    assert math.isclose(row["erased"]["normal"],ref["lost_mass"]["normal"][-1],abs_tol=1.e-8)
    assert math.isclose(row["loss"]["normal"],ref["error"]["normal"][-1],rel_tol=1.e-4,abs_tol=1.e-9)
    numbers=np.asarray(row.pop("bounds"),dtype=float)
    assert numbers.shape==(ref["banks"],len(MASS),4) and np.isfinite(numbers).all()
    assert np.all(np.abs(numbers[:,:,0]-numbers[:,:,1])<EPS)
    assert np.all(numbers[:,:,2]<=numbers[:,:,1]+EPS) and np.all(numbers[:,:,2]>=0.)
    assert np.all(np.diff(numbers[:,:,1],axis=1)<=EPS)
    row["banks"]=ref["banks"]
    row["stats"]=[]
    for i in range(len(MASS)):
        lo,hi,rect,length=numbers[:,i,:].T
        fail=lo>CAP+EPS
        tied=(~fail)&(hi>=CAP-EPS)
        assert np.all((rect>CAP+EPS)<=fail)
        row["stats"].append(dict(impossible=int(fail.sum()),threshold=int(tied.sum()),
             rectangle=int((rect>CAP+EPS).sum()),long=int((fail&(rect<CAP-EPS)).sum()),
             length=dict(Counter(str(int(x)) for x in length[fail])),
             verified=len(lo),max_bound=float(hi.max()),min_bound=float(lo.min())))
    for name,item in row.pop("proofs").items():
        value=numbers[item["bank"],item["index"]]
        assert len(item["edges"])==int(value[3])
        entity=dict(**item,layer=row["index"],category=name,mean=float(value[0]),rectangle=float(value[2]))
        check_proof(entity)
        examples.append(entity)
    return row


def score(path,prior):
    def read(filename):
        return json.loads(filename.read_bytes())
    data={"domains":{}}
    script=checksum(Path(__file__).with_name("scale_cycles.py"))
    for domain in DOMAINS:
        src=path/"cycles"/(domain+".json")
        raw=read(src)
        anchor=path/"rowgauge"/(domain+".json")
        ref=read(anchor)["rows"]
        assert raw["banks"]==12 and raw["mass"]==list(MASS) and raw["method"]==script
        assert set(ref)==set(raw["rows"])==set(map(str,range(96,192)))
        proofs=[]
        items=[compress(raw["rows"][k],ref[k],proofs) for k in sorted(ref,key=int)]
        selected=[]
        for category in ("short","long"):
            eligible=[p for p in proofs if p["category"]==category]
            if eligible:
                selected.append(max(eligible,key=lambda p:(p["index"],p["mean"])))
        data["domains"][domain]=dict(source=checksum(src),method=script,prior=checksum(anchor),
                 rows=items,summary=summarize(items,prior[domain]),examples=selected)
    verify(data,prior)
    return data


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path)
    parser.add_argument("original",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    assert __debug__
    data=score(a.runs,json.loads(a.original.read_bytes()))
    a.output.write_bytes((json.dumps(data,separators=(",",":"),allow_nan=False)+"\n").encode())
    for k,d in data["domains"].items():
        print(k,[(v["rectangle"],v["impossible"],v["long"]) for v in d["summary"]["conditions"]])
        print({n:v["energy_l2"] for n,v in d["summary"]["numerical"].items()})
