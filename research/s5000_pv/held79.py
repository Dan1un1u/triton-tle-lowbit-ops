"""Descriptive, paired R51 comparison on locked supplementary inputs.

Count the 768 fresh prompts only once, from the three complete arms on the same
board. The R51 engine was launched separately. No latency is combined across devices.
"""
import json
from pathlib import Path

import numpy as np

from audit import read
from retrieval57 import PIN,verify
from score57 import request
from stage35 import stat,validate

DATA=Path(__file__).resolve().parent/"evidence"
NAMES=("frozen","r44","budget")
DOMAINS=("hotpot","squad","lookup")
SEED=790127
REPS=20000


def paired(data):
    pins={v:k for k,v in verify(PIN.read_text().splitlines()).items()}
    groups={}
    seen=set()
    source={}
    for sample,files in (("extended44",("xfrozen44","hold64-previous","hold64")),
                         ("fresh",("fresh57-frozen","fresh57","single83"))):
        paths=[data/(f+".jsonl.gz") for f in files]
        if sample=="extended44":
            meta,arms=zip(*(validate(f,sample) for f in paths))
            assert all(len(r)==832 for r in arms)
            assert all(h["arm"]=="portable" for h in meta)
        else:
            meta,arms=zip(*(read(f) for f in paths))
            for i,(h,rows) in enumerate(zip(meta,arms,strict=True)):
                assert h["retrieval57"]=="fresh" and len(rows)==768
                assert h.get("retrieval_r51_only",False)==(i==2) and not h.get("budget_validation")
                request(sample,rows)
        board,={m["gpu"] for m in meta}
        source[sample]=dict(board=board,files=[p.name for p in paths])
        for rows in zip(*arms,strict=True):
            assert tuple(r["mode"] for r in rows)==("frozen","previous" if sample=="extended44" else "candidate","candidate")
            assert "budget_limit" in rows[-1]["worker"]["pv"]
            assert "budget_limit" not in rows[1]["worker"]["pv"]
            (sig,domain),={(r["input_hash"],r["domain"]) for r in rows}
            assert sig not in seen
            seen.add(sig)
            templ=-1
            if domain=="lookup":
                seed=pins[sig]
                assert 376<=seed and (seed>=472)==(sample=="fresh")
                templ=seed%3
            else:
                assert sample=="extended44" and domain in DOMAINS
            label=(domain,sample,templ)
            metric="fields" if templ>=0 else "token_f1"
            groups.setdefault(label,[]).append([[r["correct"],r[metric]] for r in rows])
    assert len(seen)==1600 and sorted(map(len,groups.values()))==[32]*3+[256]*3+[320,416]
    return groups,source


def analyze(data):
    groups,sources=paired(data)
    rng=np.random.default_rng(SEED)
    out=dict(n=1600,seed=SEED,reps=REPS,sources=sources,domains={})
    measures=[]
    intervals=[]
    def collect(tab,boot):
        return dict(arms={name:stat(tab[i],boot[:,i]) for i,name in enumerate(NAMES)},
                    delta={NAMES[i]+" vs "+NAMES[j]:stat(tab[i]-tab[j],boot[:,i]-boot[:,j])
                           for i in range(1,3) for j in range(i)})
    for domain in DOMAINS:
        parts=[np.array(g,dtype=float) for (d,_,_),g in sorted(groups.items()) if d==domain]
        full=np.concatenate(parts)
        assert np.all((full>=0)&(full<=1))
        score=full.mean(0)*100
        boot=np.zeros((REPS,3,2))
        for p in parts:
            for i in range(0,REPS,128):
                ix=rng.integers(len(p),size=(min(128,REPS-i),len(p)))
                boot[i:i+len(ix)]+=p[ix].sum(1)
        boot*=100/len(full)
        out["domains"][domain]=dict(n=len(full),sizes=list(map(len,parts)),**collect(score,boot))
        measures.append(score[:,0])
        intervals.append(boot[:,:,0])
    out["macro"]=collect(np.mean(measures,axis=0),np.mean(intervals,axis=0))
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    z=analyze(DATA)
    (DATA/"held79.json").write_bytes((json.dumps(z,indent=2,allow_nan=False)+"\n").encode())
    print(z["macro"])
