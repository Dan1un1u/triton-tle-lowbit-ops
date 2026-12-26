"""Validate outlier ablations and their prepacked matrix service controls."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def verify_cost(trace,base):
    assert trace["repeats"]==32 and trace["panels"]==12
    assert set(trace["results"])=={"144","191"}
    for idx,res in trace["results"].items():
        assert trace["sources"][idx]==base["layers"][idx]["source"]
        assert len(res["live_columns"])==12 and 0<max(res["live_columns"])<=64
        expect={(0,640),(1,0)}|{(a,n) for a in (2,3) for n in (32,64,96,128,192,256,384,512,640)}
        for row in res["records"]:
            expect.remove((row["arm"],row["cols"]))
            assert len(row["cycles"])==9 and min(row["cycles"])>0
            assert median(row["cycles"])==row["median"]
            assert len(row["checks"])==(4 if row["arm"]==3 else 2)
            assert all(0<=x<1.e-4 for x in row["checks"])
        assert not expect


def summary(data,reference):
    assert data["banks"]==12 and data["counts"]==[4,8,16,24] and data["limits"]==[0,1,4,16,64,256,1024]
    rows=data["layers"]
    assert set(map(int,rows))==set(range(96,192))
    ordered=[rows[str(i)] for i in range(96,192)]
    assert len({s["source"] for s in ordered})==96
    assert all(0<r["banks"]<=48 and 0<r["rows"]<=64*r["banks"] for r in ordered)
    report={}
    for first,last,name in [(96,144,"24576"),(144,192,"32768"),(96,192,"all")]:
        group=ordered[first-96:last-96]
        energy=np.array([r["energy"] for r in group])
        assert (energy>0.).all()
        nr=sum(r["rows"] for r in group)
        nb=sum(r["banks"] for r in group)
        panels=np.array(data["counts"])*nb
        result={}
        erased=None
        for limit in data["limits"]:
            term=str(limit)
            losses=np.array([r["errors"][term] for r in group])
            work=np.array([r["work"][term] for r in group]).sum(0)
            assert (losses>=0.).all() and np.isfinite(losses).all()
            assert work.shape==(4,6)
            assert (work[:,0]<=limit*panels).all()
            assert (work[:,:3]>=0).all() and (work[:,1:3]<=work[:,:1]).all()
            assert (work[:,3]<=work[:,4]).all() and (work[:,5]<=work[:,4]).all()
            if erased is not None:
                assert (work[:,3]<=erased+1.e-5).all()
            erased=work[:,3]
            metrics={}
            for arm,label in enumerate(("clip","correct")):
                rel=np.sqrt(losses[:,arm]/energy[:,None])
                metrics[label]=dict(pooled=np.sqrt(losses[:,arm].sum(0)/sum(energy)).tolist(),
                    max=rel.max(0).tolist(),reaching_1pct=(rel>=.01).sum(0).tolist())
            if limit==0:
                assert metrics["clip"]==metrics["correct"] and not work[:,0].any()
            result[term]=dict(**metrics,
                exceptions=(work[:,0]/panels).tolist(),touched_keys=(work[:,1]/panels).tolist(),
                touched_rows=(work[:,2]/panels).tolist(),mass_lost=(work[:,3]/work[:,4]).tolist(),
                mass_recovered=(work[:,5]/work[:,4]).tolist())
        report[name]=dict(rows=nr,banks=nb,energy=float(energy.sum()),options=result)
    group=report["all"]
    assert group["rows"]==reference["rows"] and isclose(group["energy"],reference["energy"],rel_tol=2.e-6)
    assert np.allclose(group["options"]["0"]["correct"]["pooled"],
                       reference["errors"]["original"]["pooled"],rtol=2.e-5,atol=5.e-8)
    return report


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("screens",type=Path)
    a.add_argument("timing",type=Path)
    a.add_argument("evidence",type=Path)
    args=a.parse_args()
    timing=read(args.timing)
    pages=read(args.evidence/"pages.json")
    proof=dict(numerical_ablation=True,mac_only_prepacked=True,timing=timing,timing_source=sha(args.timing),
               counts=pages["counts"],domains={})
    for t in ("base","repeat","tables"):
        path=args.screens/("exc-"+t+".json")
        rows=read(path)
        if t=="base":
            verify_cost(timing,rows)
        stats=summary(rows,pages["results"][t]["all"])
        proof["domains"][t]=dict(**stats,source=sha(path))
        print(t,[(k,round(v["correct"]["pooled"][-1]*100,3),round(v["touched_keys"][-1],1))
                 for k,v in stats["all"]["options"].items()])
    dst=args.evidence/"exceptions.json"
    dst.write_bytes((json.dumps(proof,allow_nan=False,separators=(",",":"))+"\n").encode())
