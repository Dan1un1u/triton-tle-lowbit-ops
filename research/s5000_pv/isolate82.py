"""R30 / R44 / R30 using three independent engines on one board.

Both controls start the original R30 libraries in the single model slot.
Check their identities using the prior slot of a validated three-way run.
The controls are two observations of the same 384 prompts. Keep both
brackets visible and give each prompt one vote, never 768 independent votes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from adaptive_analysis import check_calls
from audit import read
from proof_chain import audit,sha
from stage35 import validate,stat,bootstrap,TIMES,SIZES


NAMES=("before","candidate","after")
SEED=82261227
REPS=20000


def verify(paths,op,ir,prior):
    ref,refrows=read(prior)
    assert ref["crossover"]=="triple" and ref["crossover_slot"]==1
    assert not ref.get("same_writer") and not ref.get("budget51")
    assert len(refrows)==384 and all(x["mode"]=="previous" for x in refrows)
    old=ref["dispatch"]["previous"]
    assert old["variant"].endswith("postexp-epi-g1x0") and old["guard"]["variant"].endswith("postexp")
    operator=json.loads(op.read_bytes())
    assert ref["gpu"]==operator["gpu"]
    assert all(x["prior_proof"]=={k:v for k,v in old.items() if k!="guard"}
               for x in operator["measurements"])
    assert len(set(sha(p) for p in paths))==3
    proof=audit(op,[paths[1]],ir)
    assert proof["n"]==384 and proof["modes"]==["candidate"]
    arms={}
    meta={}
    for name,path in zip(NAMES,paths,strict=True):
        m,rows=validate(path,"stage")
        h,_=read(path)
        assert h["warmup"]==4 and m["mode"]=="candidate" and m["arm"]=="portable"
        assert all(h[k]==ref[k] for k in ("gpu","torch","vllm","triton","options"))
        assert not ({"previous","budget"}&set(h["dispatch"])) and not h.get("crossover")
        assert h["adaptive"] and h["protected"]==[4,14,45]
        assert all(a["input_hash"]==b["input_hash"] for a,b in zip(rows,refrows,strict=True))
        if name=="candidate":
            assert h["dispatch"]["pv"]==ref["dispatch"]["pv"]
            assert h["dispatch"]["ingress"]==ref["dispatch"]["ingress"]
            assert all(row["worker"]["ingress"]["calls"]==192 for row in rows)
        else:
            assert h["dispatch"]["pv"]==old and "ingress" not in h["dispatch"]
            for row in rows:
                assert "ingress" not in row["worker"]
                check_calls(row["worker"]["pv"],h["protected"])
        arms[name]=rows
        meta[name]=m
    return dict(proof=proof,previous_proof=sha(prior),metadata=meta),arms


def summarize(arms,seed=SEED,reps=REPS):
    groups={k:np.array([x["domain"]==k for x in arms["candidate"]]) for k in SIZES["stage"]}
    weights=[int(g.sum()) for g in groups.values()]
    assert sum(weights)==384
    raw=np.array([[[v[t+"_s"]*1000. for t in TIMES] for v in arms[k]] for k in NAMES])
    assert raw.shape==(3,384,3) and np.all(np.isfinite(raw)) and np.all(raw>0)
    assert np.all(raw[:,:,2]+.1>=raw[:,:,0]+raw[:,:,1])
    deltas=raw[1]-(raw[0]+raw[2])*.5
    both=np.concatenate((raw,deltas[None]),axis=0)
    means=both.mean(1)
    sims=np.average(bootstrap(both.transpose(1,0,2),groups,reps,seed),axis=0,weights=weights)
    out=dict(seed=seed,reps=reps,n=384,units="ms",domain_counts=weights,arms={},comparisons={})
    for i,name in enumerate(NAMES):
        out["arms"][name]=stat(means[i],sims[:,i])
    for u,v in ((1,0),(1,2),(2,0)):
        a,b=NAMES[u],NAMES[v]
        same=sum(p["output_hash"]==q["output_hash"] for p,q in zip(arms[a],arms[b],strict=True))
        out["comparisons"][a+" vs "+b]=dict(same_tokens=same,delta=stat(means[u]-means[v],sims[:,u]-sims[:,v]),
                                              speed=stat(means[v]/means[u],sims[:,v]/sims[:,u]))
    out["diff_to_bracket"]=stat(means[3],sims[:,3])
    out["ratio_to_bracket"]=stat((means[0]+means[2])*.5/means[1],(sims[:,0]+sims[:,2])*.5/sims[:,1])
    out["decode_by_64"]=deltas[:,1].reshape(6,64).mean(1).tolist()
    return out


def analyze(paths,op,ir,prior):
    checks,arms=verify(paths,op,ir,prior)
    return dict(checks=checks,**summarize(arms))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Python assertions required")
    p=argparse.ArgumentParser()
    for key in ("before","candidate","after","op","ir","prior","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    z=analyze([a.before,a.candidate,a.after],a.op,a.ir,a.prior)
    a.output.write_bytes((json.dumps(z,indent=2,allow_nan=False)+"\n").encode())
    print(z["comparisons"])
    print(z["diff_to_bracket"],z["decode_by_64"])
