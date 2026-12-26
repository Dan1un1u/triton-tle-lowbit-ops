"""Account for the accuracy bought by computing P127 rather than dropping its panels."""
from argparse import ArgumentParser
import math
from pathlib import Path

import numpy as np

from component_summary import digest
from evidence import read
from qa_summary import TASKS, validate

METHODS=["integer","omit","centroid","mass_only","mass_with_centroid"]


def best_blend(gram,energy,left,right):
    """Oracle lower bound within the affine line spanned by two outputs.

    Grant each complete layer-instance, including each prompt, its *own*
    scalar. Neither per-row variation nor more general reconstructions are
    covered by this bound. Input is an error Gram matrix, not output data.
    """
    a=gram[:,left,left]
    dot=a-gram[:,left,right]
    span=a+gram[:,right,right]-2*gram[:,left,right]
    coeff=np.divide(dot,span,out=np.zeros_like(a),where=span>0.)
    best=a-2*dot*coeff+span*(coeff**2)
    scale=1.e-10*energy
    assert np.all(best>=-scale) and np.all(best<=np.minimum(a,gram[:,right,right])+scale)
    loss=np.maximum(0.,best)
    return dict(pooled=float(np.sqrt(loss.sum()/energy.sum())),
                maximum=float(np.sqrt(np.max(loss/energy))),
                failures=int((loss>=.0001*energy).sum()),
                common=float(dot.sum()/span.sum()) if span.sum()>0. else 0.)


def aggregate(rows):
    assert rows
    norm=np.array([r["reference"] for r in rows],dtype=float)
    g=np.asarray([r["gram"] for r in rows],dtype=float)
    assert np.isfinite(g).all() and (norm>0.).all()
    assert g.shape==(len(rows),len(METHODS),len(METHODS))
    assert np.allclose(g,g.swapaxes(-1,-2))
    assert (np.linalg.eigvalsh(g)[:,0]>=-1.e-10*norm).all()
    losses=g.diagonal(axis1=1,axis2=2)
    assert (losses>=0).all()
    public={}
    for i,k in enumerate(METHODS):
        rel=np.sqrt(losses[:,i]/norm)
        public[k]=dict(pooled=math.sqrt(losses[:,i].sum()/norm.sum()),maximum=float(rel.max()),
                       failures=int((rel>=.01).sum()),better_than_integer=int((losses[:,i]<losses[:,0]).sum()))
    active=0
    for i,r in enumerate(rows):
        assert 0<=r["invalid"]<=r["hits"]<=32*8192 and r["checked"]==32*8192*128
        assert -1.e-6<=r["lost"]<=r["hits"]+1.e-6 and 0<=r["l2"]<.01
        assert 0<=r["pairs"]<=32*8192*32768 and bool(r["hits"])==bool(r["pairs"])
        assert abs(math.sqrt(g[i,0,0]/norm[i])-r["algorithm_l2"])<1.e-8
        if r["pairs"]:
            active+=1
        else:
            assert np.max(np.abs(g[i]))==0.
    small={}
    mass=np.array([r["lost"]/(32*8192) for r in rows])
    populated=np.array([r["pairs"]>0 for r in rows])
    for threshold in (.001,.003,.005,.01):
        selected=populated & (mass<=threshold)
        small[str(threshold)]=dict(layers=int(selected.sum()),
            failures=int((selected & (g[:,1,1]>=.0001*norm)).sum()))
    return dict(layers=len(rows),active=active,methods=public,small_mass=small,
                oracle_drop_center=best_blend(g,norm,1,2),
                oracle_integer_center=best_blend(g,norm,0,4),
                invalid_if_omitted=sum(r["invalid"] for r in rows),
                removed_mass=sum(r["lost"] for r in rows)/(len(rows)*32*8192))


def evaluate(report):
    assert set(report["domains"])==TASKS and report["basis"]==METHODS
    seen=set()
    combined=[]
    groups={}
    for name,group in report["domains"].items():
        rows=group["records"]
        assert [r["index"] for r in rows]==list(range(96,192))
        for r in rows:
            assert len(r["source"])==64 and r["source"] not in seen
            seen.add(r["source"])
        combined.extend(rows)
        groups[name]=aggregate(rows)
    return {**groups,"all":aggregate(combined)}


def analyze(root, *, methods=METHODS, subdir='pv-omit', script='pv_omission.py', evaluate_rows=evaluate):
    meta=read(root/"untimed.json")
    raw=root/"run/results/spot.json"
    items=validate(raw,meta["binary"],meta["board"])
    path=root/"run"/subdir
    ref=digest(path/"pv_mixed_reference.py")
    summary=dict(board=meta["board"],binary=meta["binary"],basis=methods,
                 source=digest(raw),reference=ref,observer=digest(path/script),domains={})
    configs=set()
    for t in sorted(TASKS):
        proof=root/f"qa-{t}.json"
        original=read(proof)
        assert original["k640"]==meta["binary"] and original["series"]==t
        captured={}
        files=sorted(path.glob(t+"-*-of-*.json"))
        for file in files:
            arm=read(file)
            assert arm["input"]=="qa-audit-"+t and arm["basis"]==methods and arm["reference"]==ref
            configs.add(arm["config"])
            for key,row in arm["rows"].items():
                base=original["rows"][key]
                i=int(key)
                assert i not in captured and row["source"]==base["source"]
                assert row["checked"]==base["checked_values"] and row["pairs"]==base["surviving"]
                for k in ("l2","algorithm_l2"):
                    assert abs(row[k]-base[k])<1.e-7
                captured[i]=dict(index=i,**row)
        item=next(x for x in items if x["domain"]==t)
        summary["domains"][t]=dict(audit=digest(proof),input_hash=item["input_hash"],
                                    records=[captured[i] for i in sorted(captured)],
                                    measurements={f.name:digest(f) for f in files})
    assert len(configs)==1
    summary["config"]=next(iter(configs))
    summary["summary"]=evaluate_rows(summary)
    return summary


if __name__=="__main__":
    import json
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    result=analyze(a.root)
    print(result["summary"]["all"])
    a.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
