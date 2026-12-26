"""Compare a single prior-chunk permutation with resource-free controls.

The limited calibration panel counts here do not subsume the seven-domain
production fit. The objective is diagnostic. The input tensors are from
a separate collection of synthetic documents, never the QA requests.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from interval_oracle import optimum

TAGS=("base","repeat","tables")
POINTS=[4,8,16,24]


def screen(doc,ref):
    assert doc["counts"]==list(range(1,25)) and doc["banks"]==12
    rows=doc["rows"]
    assert set(map(int,rows))==set(range(144,192))
    groups=[rows[str(i)] for i in range(144,192)]
    assert len(set(d for g in groups for d in g["source"]))==96
    energy=np.array([g["energy"] for g in groups])
    assert sum(g["rows"] for g in groups)==ref["rows"]
    assert np.isclose(energy.sum(),ref["energy"],rtol=2.e-6)
    result={}
    for m in doc["modes"]:
        errors=np.array([g["error"][m] for g in groups])
        assert np.all(errors>=0)
        pooled=np.sqrt(errors.sum(0)/energy.sum())
        rel=np.sqrt(errors/energy[:,None])
        if m in ("original","q0_token","bank_token"):
            assert np.allclose(pooled[np.array(POINTS)-1],ref["errors"][m]["pooled"],rtol=1.e-6)
        result[m]=dict(pooled=pooled.tolist(),max=rel.max(0).tolist(),failures=(rel>=.01).sum(0).tolist())
    return result


def fit(inputs,modes):
    group_energy=np.array([[[h["energy"] for h in row["heads"]] for row in records]for records in inputs])
    count=np.array([[[h["rows"] for h in row["heads"]] for row in records]for records in inputs])
    assert np.all(group_energy>0.)
    features={}
    for m in modes:
        err=np.array([[[h["error"][m] for h in row["heads"]] for row in records]for records in inputs])
        assert err.shape==(3,48,4,24) and np.min(err)>-1.e-11
        err=np.pad(np.maximum(err,0.),[(0,0)]*3+[(1,0)])
        assert np.allclose(err[:,:,:,0],0.)
        selections={}
        for tag in ("all",*TAGS):
            active=[i for i,t in enumerate(TAGS)if t!=tag]
            take=[]
            for idx in range(48):
                residual=err[active,idx,:]
                energy=group_energy[active,idx,:]
                charge=residual/(.004**2*energy.sum(1)[:,None,None])
                allow=(residual<=.006**2*energy[:,:,None]).all(0)
                allow[(count[active,idx,:]<384).any(0),1:]=False
                total,pick=optimum(np.arange(25),charge.transpose(1,2,0),allow)
                assert sum(pick)==total
                take.append(list(pick))
            take=np.asarray(take)
            cumulative=np.take_along_axis(err,take[None,:,:,None],axis=-1)[:,:,:,0]
            score=np.sqrt(cumulative.sum(2)/group_energy.sum(2))
            groups=np.sqrt(cumulative/group_energy)
            assert score[active].max()<=.004+1.e-9 and groups[active].max()<=.006+1.e-9
            rec=dict(panels=int(take.sum()),active_layers=int(np.count_nonzero(take.sum(1))),
                     train_max=float(score[active].max()),train_head_max=float(groups[active].max()))
            if tag!="all":
                held=score[TAGS.index(tag)]
                rec.update(held_max=float(held.max()),held_failures=int((held>=.01).sum()))
            else:
                rec.update(per_layer=take.sum(1).tolist(),per_head=take.tolist())
            selections[tag]=rec
        features[m]=selections
    return features


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("directory",type=Path)
    args.add_argument("evidence",type=Path)
    a=args.parse_args()
    pages=json.loads((a.evidence/"pages.json").read_bytes())
    results=dict(context=32768,banks=12,interval=[640,16000],inputs={})
    values=[]
    for t in TAGS:
        data=(a.directory/f"prev-{t}.json").read_bytes()
        doc=json.loads(data)
        report=screen(doc,pages["results"][t]["chunks"]["32768"])
        values.append([doc["rows"][str(i)] for i in range(144,192)])
        results["inputs"][t]=dict(sha=sha256(data).hexdigest(),screens=report)
        print(t,[round(r["pooled"][7]*100,3) for r in report.values()])
    results["fit"]=fit(values,doc["modes"])
    for k,item in results["fit"].items():
        print(k,item["all"]["panels"],*(item[t]["held_failures"]for t in TAGS))
    (a.evidence/"temporal.json").write_bytes((json.dumps(results,separators=(",",":"),allow_nan=False)+"\n").encode())
