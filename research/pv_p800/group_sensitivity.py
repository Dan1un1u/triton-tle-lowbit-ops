"""Describe how a *hypothetical* per-head PV error target interacts with the K/V sharing granularity.

This is an offline sensitivity calculation. No per-head test result is encoded in
the model. It keeps measured hidden states and interval counts fixed. A protection
action here can only turn off the whole integer interval for a chosen unit.
"""
from argparse import ArgumentParser
from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from evidence import read
from stage_results import write

PROBES=("trajectory","hotpot","squad","lookup")
GOAL=.01


def load(paths):
    sources={}
    counts=[]
    for arm,path in zip(PROBES,paths):
        doc=read(path)
        assert (doc["first"],doc["last"])==(0,192) and set(map(int,doc["rows"]))==set(range(192))
        if arm!="trajectory":
            assert doc["series"]==arm
        s=[doc["rows"][str(q)] for q in range(96,192)]
        assert all(u["checked_values"]==33554432 and u["l2"]<GOAL and not u["head_layout"] for u in s)
        budget=[v["per_q_head"] for v in s]
        if counts:
            assert counts==budget
        counts=budget
        sources[arm]=dict(source=sha256(path.read_bytes()).hexdigest(),binary=doc["k640"],plan=doc["plan"],
            alg=[v["algorithm_head_l2"] for v in s],impl=[v["head_l2"] for v in s],
            layer=[v["algorithm_l2"] for v in s])
    return dict(counts=counts,inputs=sources)


def pool_exposure(budget,unsafe):
    """Fewer independent groups can increase mandatory collateral protection."""
    assert budget.shape==unsafe.shape and budget.shape[1]==32
    assert unsafe.dtype==np.bool_ and not np.any(unsafe & (budget==0))
    group=budget.reshape(-1,8)
    assert np.all(group==group[:,0:1])
    count=unsafe.reshape(-1,8).sum(axis=1)
    records={}
    for width in (1,2,4,8,32):
        removed=np.repeat(unsafe.reshape(-1,width).any(1),width).reshape(budget.shape)
        fixed=int(budget[removed].sum())
        # Grouping across a KV boundary is disallowed, unless the action
        # is the single all-layer switch. Each affected KV head has an
        # exact integer minimum if a free permutation of its Q heads is allowed.
        best=fixed if width==32 else int((group[:,0]*width*((count+width-1)//width)).sum())
        assert best<=fixed
        records[str(width)]=dict(adjacent=fixed,ideal=best,
            adjacent_fraction=fixed/int(budget.sum()),ideal_fraction=best/int(budget.sum()))
    return records


def miss_report(budget,scores,unsafe):
    check=scores.max(axis=0)
    failed=(check>=GOAL)
    choices={}
    for w in (1,8,32):
        admitted=~np.repeat(unsafe.reshape(-1,w).any(axis=1),w).reshape(unsafe.shape)
        choices[str(w)]=dict(dropped=int(budget[~admitted].sum()),missed=int((admitted&failed).sum()),
                            max_remaining=float(check[admitted].max(initial=0.)))
    return choices


def decoded(policy):
    assert policy["policy"]==29 and policy["layout"]=="window12x2"
    return [[(value>>shift)&63 for value in row for _ in range(8)]
            for shift in (0,12) for row in policy["per_layer"]]


def compute(pack,fixed,spot):
    counts=np.array(pack["counts"])
    s=pack["inputs"]
    assert s["trajectory"]["source"]==fixed["source"]
    assert tuple(s)==PROBES and counts.shape==(96,32) and counts.dtype.kind in "iu"
    assert counts.min()>=0 and counts[:48].max()<=24 and counts[48:].max()<=37
    for name,item in s.items():
        assert item["binary"]==spot["binary"]==fixed["k640"]
        assert item["plan"]==fixed["plan"]
        if name!="trajectory":
            proof=spot["results"][name]
            assert item["source"]==proof["source"]
            cap=max(proof["blocks"][k]["worst_head"] for k in ("24576","32768"))
            assert math.isclose(cap,float(np.max(item["impl"])))
            assert math.isclose(proof["max_head_pv"],float(np.max(item["alg"])))
    all_q=np.array([x["alg"] for x in s.values()])
    assert all_q.shape==(4,96,32) and np.isfinite(all_q).all() and np.all(all_q>=0)
    assert not np.any(all_q[:,counts==0])
    assert np.isfinite(np.asarray([x["impl"] for x in s.values()])).all()
    assert np.max([x["impl"] for x in s.values()])<GOAL
    assert np.max([x["layer"] for x in s.values()])<GOAL
    trajectory,qa=all_q[0],all_q[1:]
    assert math.isclose(float(trajectory.max()),fixed["maximum_head_pv"])
    loc=np.unravel_index(qa.argmax(),qa.shape)
    fail=qa>=GOAL
    union=fail.any(0)
    return dict(total=int(qa.size), exposed=int((counts>0).sum())*3,
        observations_over=int(fail.sum()),unique_groups_over=int(union.sum()),
        all_three=int(fail.all(0).sum()),max_pv=float(qa.max()),
        worst=dict(domain=PROBES[1+loc[0]],slot=int(loc[1])+96,layer=int(loc[1])%48,
                   query_head=int(loc[2]),trajectory_and_qa=all_q[:,loc[1],loc[2]].tolist()),
        head_panels=int(counts.sum()),oracle=pool_exposure(counts,union),
        predict={str(t):miss_report(counts,qa,trajectory>=t) for t in (.01,.005,.003)})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("tag")
    parser.add_argument("stack",type=Path)
    parser.add_argument("spot",type=Path)
    args=parser.parse_args()
    data=load([args.stack]+[args.spot/("qa-"+key+".json") for key in PROBES[1:]])
    assert data["counts"]==decoded(read(args.folder/"stage_ledger.json")["sources"][args.tag]["pv_dispatch"])
    result=compute(data,read(args.folder/"full_layers.json")[args.tag],
                    read(args.folder/f"qa_{args.tag}.json"))
    write(args.folder/f"head_risk_{args.tag}.json",dict(records=data,summary=result))
    print(args.tag,result["observations_over"],result["max_pv"],result["oracle"]["8"])
