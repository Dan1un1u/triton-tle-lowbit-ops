"""Scores only. Compare within each card, count each input once per domain.

Use the two original QA cohorts, keeping the cohort sizes fixed. For retrieval
use only the same-device three-arm runs recheck and fresh. Resample within
cohort and template, never resample individual fields or duplicate generations.
These are secondary, descriptive estimates. See report44 for the separate
primary and held-out results. No non-inferiority margin was prescribed.
"""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from audit import read
from retrieval57 import schedule
from score57 import request
from stage35 import stat, validate

ROOT=Path(__file__).resolve().parent
SEED=72027
REPS=20000


def summarize(groups,arms,seed):
    assert len(arms) in (2,3)
    rng=np.random.default_rng(seed)
    data=np.concatenate(groups,axis=0)
    assert data.ndim==3 and data.shape[1:]==(len(arms),2)
    assert ((data>=0)&(data<=1)).all()
    n=len(data)
    assert n in (512,960)
    reps=np.zeros((REPS,len(arms),2),dtype=float)
    for part in groups:
        assert len(part)>0
        for i in range(0,REPS,256):
            ix=rng.integers(len(part),size=(min(256,REPS-i),len(part)))
            reps[i:i+len(ix)]+=part[ix].sum(1)
    reps*=100/n
    means=data.mean(0)*100
    result=dict(n=n,seed=seed,reps=REPS,group_sizes=list(map(len,groups)),arms={},changes={})
    for i,arm in enumerate(arms):
        result["arms"][arm]=stat(means[i],reps[:,i])
        for j in range(i):
            delta=data[:,i]-data[:,j]
            result["changes"][arm+" vs "+arms[j]]=dict(
                delta_pp=stat(means[i]-means[j],reps[:,i]-reps[:,j]),
                gains=(delta>0).sum(0).tolist(),losses=(delta<0).sum(0).tolist())
    return result


def study(data):
    ids=set()
    reports={}
    qas={"hotpot":[],"squad":[]}
    controls=("frozen","candidate")
    def checked(label,paths,meta,groups):
        assert len({h["gpu"] for h in meta})==1
        assert all(len(g)==len(groups[0]) for g in groups)
        reports[label]=dict(files={p.name:sha256(p.read_bytes()).hexdigest() for p in paths},
                            board=meta[0]["gpu"],n=len(groups[0]))
        for group in zip(*groups,strict=True):
            key=group[0]["input_hash"]
            assert key not in ids
            assert all(r["input_hash"]==key and r["domain"]==group[0]["domain"] for r in group)
            ids.add(key)
    for label,section,files in (("stage","stage",("fr31","stage44")),
                                ("extra","extended44",("xfrozen44","xcand44"))):
        paths=[data/(name+".jsonl.gz") for name in files]
        meta,g=zip(*(validate(f,section) for f in paths))
        assert [h["mode"] for h in meta]==list(controls)
        assert all(h["arm"]=="portable" for h in meta)
        checked(label,paths,meta,[[r for r in b if r["domain"] in qas] for b in g])
        for domain in qas:
            arrays=[[[r["correct"],r["token_f1"]] for r in b if r["domain"]==domain] for b in g]
            qas[domain].append(np.stack(arrays,axis=1))
    qa={name:summarize(groups,controls,SEED+i) for i,(name,groups) in enumerate(qas.items())}
    assert qa["hotpot"]["group_sizes"]==[192,320] and qa["squad"]["group_sizes"]==[96,416]
    templates=[]
    labels=("frozen","matched","candidate")
    for label,prefix in (("recheck","ret57"),("fresh","fresh57")):
        paths=[data/(prefix+tag+".jsonl.gz") for tag in ("-frozen","-matched","")]
        meta,g=zip(*(read(f) for f in paths))
        checked(label,paths,meta,g)
        assert all(all(r["mode"]==name for r in arm) for name,arm in zip(labels,g,strict=True))
        assert all(h["retrieval57"]==label and not h.get("budget_validation") for h in meta)
        scores=np.stack([request(label,b)[:,:2] for b in g],axis=1)/100
        templates.extend(scores[np.array(schedule(label))%3==t] for t in range(3))
    assert reports["recheck"]["board"]==reports["fresh"]["board"]
    look=summarize(templates,labels,SEED+2)
    # The recheck run includes both original 96-prompt sets, 64 per template.
    assert look["group_sizes"]==[64]*3+[256]*3 and len(ids)==1984
    return dict(unique_inputs=len(ids),scores_only=True,sources=reports,**qa,lookup=look)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    data=ROOT/"evidence"
    doc=study(data)
    (data/"domains72.json").write_bytes((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())
    for k in ("hotpot","squad","lookup"):
        print(k,doc[k]["n"],doc[k]["changes"]["candidate vs frozen"])
