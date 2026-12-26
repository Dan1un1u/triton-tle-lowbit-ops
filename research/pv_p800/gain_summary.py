"""Aggregate gain ablations with declared information budgets and leave-one-out tests."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

DOMAINS=("base","repeat","tables")


def inputs(root):
    records=[]; hashes={}; setup=None; common=None
    for name in DOMAINS:
        src=(root/"priorA"/("gain-"+name+".json")).read_bytes()
        doc=json.loads(src)
        hashes[name]=sha256(src).hexdigest()
        ctrl=json.loads((root/"rowgauge"/("exc-"+name+".json")).read_bytes())["layers"]
        rows=doc.pop("rows")
        assert doc["policy"]==29 and doc["banks"]==12
        assert setup is None or doc==setup
        setup=doc
        assert set(rows)==set(ctrl)==set(map(str,range(96,192)))
        ordered=[rows[str(i)] for i in range(96,192)]
        spans=[r["span"] for r in ordered]
        assert common is None or common==spans
        common=spans
        assert sum(n for group in spans for _,n in group)==1100
        for i,r in rows.items():
            c=ctrl[i]
            assert c["source"]==r["source"]
            assert sum(a[0] for a in r["stats"])==c["banks"]
            assert sum(a[1] for a in r["stats"])==c["rows"]
            assert math.isclose(sum(a[2] for a in r["stats"]),c["energy"],rel_tol=2.e-6)
        records.append(ordered)
    matrix=lambda key:np.array([[v[key] for v in lst] for lst in records],dtype=float)
    return hashes,setup["gains"],matrix("stats"),matrix("scores"),matrix("oracle")


def outcome(x,e):
    assert x.shape==e.shape==(3,96,4) and (x>=0).all()
    def stats(error,energy):
        a=np.sqrt(error.sum(axis=-1)/energy.sum(axis=-1))
        return dict(pooled=float(np.sqrt(error.sum()/energy.sum())),worst=float(a.max()),
                    reaching_1pct=int((a>=.01).sum()))
    return {name:stats(xx,ee) for name,xx,ee in zip(DOMAINS,x,e)} | {"all":stats(x,e)}


def analyze(root):
    src,gains,stats,data,oracle=inputs(root)
    energy=stats[:,:,:,2]
    assert data.shape==(3,96,4,len(gains),3)
    loss=data[...,0]
    assert (oracle<=loss.min(axis=-1)+1.e-9).all()
    results={}
    for i,g in enumerate(gains):
        score=outcome(loss[...,i],energy)
        score["erased"]=float(data[:,:,:,i,1].sum()/stats[:,:,:,3].sum())
        score["clipped"]=float(data[:,:,:,i,2].sum()/stats[:,:,:,3].sum())
        if g<=127:
            assert score["clipped"]<1.e-6
        results[str(g)]=score
    idx=np.argmin(loss.sum((0,1,2)))
    ref=gains.index(127)
    optimistic=loss.min(axis=-1)
    layer=np.argmin(loss.sum(axis=0),axis=-1)
    winner=lambda x:np.take_along_axis(loss,x[...,None],axis=-1)[...,0]
    options=dict(one=int(gains[idx]),fixed=results[str(gains[idx])],
                 fitted_head=outcome(winner(layer[None]),energy),
                 oracle_head=outcome(optimistic,energy),oracle_bank=outcome(oracle,energy))
    for kind in ("global","head"):
        choices=[]
        for held in range(3):
            training=loss[[i for i in range(3) if i!=held]].sum(0)
            objective=training if kind=="head" else training.sum((0,1),keepdims=True)
            arg=np.argmin(objective,axis=-1)
            # Give exact ties to the current setting, including inactive heads.
            choices.append(np.where(objective[...,ref]==objective.min(-1),ref,arg))
        chosen=np.array(choices)
        options["held_"+kind]=dict(score=outcome(winner(chosen),energy),
            choices={name:{str(g):int((x==i).sum()) for i,g in enumerate(gains) if (x==i).any()}
                for name,x in zip(DOMAINS,chosen)})
    return dict(input_digests=src,selected_panels=1100,source_rows=int(stats[:,:,:,1].sum()),
        unquantized_energy=float(energy.sum()),grid=results,policies=options)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("inputs",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    doc=analyze(a.inputs)
    a.out.write_bytes((json.dumps(doc,allow_nan=False,separators=(",",":"))+"\n").encode())
    print(doc["policies"]["one"],doc["grid"]["127"]["all"])
    for name,d in doc["policies"].items():
        if isinstance(d,dict):
            print(name,d.get("score",d)["all"])
