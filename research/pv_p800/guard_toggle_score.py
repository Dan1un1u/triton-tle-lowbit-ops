"""Paired per-query effect of moving the risk-bit copy before normalization."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from crossover_score import stamp
from evidence import read, verify_options, validate_history, METRICS, dispatch_sample
from stage_results import write
from write_repeat import ORDERS, expected_inputs, EVD


def assignment(j):
    seq=ORDERS[j%len(ORDERS)]
    return seq+tuple(1-x for x in seq)


def compute(records):
    n=len(records)
    assert n in (24,96) and n==len({r["meta"]["input_hash"] for r in records})
    strata={}
    pairs=Counter()
    for j,row in enumerate(records):
        meta=row["meta"]
        strata.setdefault((meta["domain"],meta["shard"]),[]).append(j)
        arms=row["arms"]
        assert tuple(e["early"] for e in arms)==assignment(j)
        for entry in arms:
            assert entry["async_copies"]==[48*entry["early"]]*4
            assert all(len(entry[x])==64 for x in ("tokens","first"))
            assert len(entry["repairs"])==4 and min(entry["repairs"])>=0
            assert type(entry["correct"]) is bool
        # 257 pages per request tend to rotate. Pair only by visit modulo 4.
        # The actual page order is observed in a distinct, untimed experiment.
        for a,b in zip(arms[:4],arms[4:]):
            assert a["early"]!=b["early"]
            pairs["comparisons"]+=1
            for key in ("first","tokens","correct","repairs"):
                pairs[key]+=int(a[key]==b[key])
            if a["tokens"]==b["tokens"]:
                assert a["first"]==b["first"] and a["correct"]==b["correct"]
    times=np.array([[z["seconds"] for z in row["arms"]] for row in records])*1000.
    assert times.shape==(n,8,3) and np.isfinite(times).all() and times.min()>0
    score=np.array([[int(z["correct"]) for z in row["arms"]] for row in records])
    sign=np.array([[1-2*i for i in assignment(j) ] for j in range(n)])
    assert np.all(sign.sum(0)==0) and np.all(sign[:,:4]==-sign[:,4:])
    delta=(times[:,:4]-times[:,4:])*sign[:,:4,None]
    means=[times[sign==s].reshape(n,4,3).mean(1) for s in (1,-1)]
    assert np.allclose(delta.mean(1),means[0]-means[1])
    rng=np.random.default_rng(261226)
    idx=np.concatenate([rng.choice(v,size=(20000,len(v))) for _,v in sorted(strata.items())],axis=1)

    def estimate(d):
        assert d.shape==(n,)
        samples=d[idx].mean(1)
        return dict(mean=float(d.mean()),median=float(np.median(d)),
                    ci95=np.percentile(samples,[2.5,97.5]).tolist())

    return dict(n=n,runs=8*n,seed=261226,resamples=len(idx),equal=dict(pairs),
        means_ms=[t.mean(0).tolist() for t in means],
        exact=[int(score[sign==s].sum()) for s in (1,-1)],
        exact_change=estimate((-score*sign).mean(1)*2),
        saved_ms={key:estimate(d) for key,d in zip(METRICS,delta.mean(1).T)},
        late_first_ms=delta[sign[:,:4]==1].mean(0).tolist(),
        early_first_ms=delta[sign[:,:4]==-1].mean(0).tolist())


def analyze(raw,folder=EVD):
    d=read(raw)
    board=verify_options(d)
    assert d["arm"]=="portable" and d["guard_cross"] and d["natural"] and d["switchback"]
    assert not d.get("untimed_pv_shadow") and not d.get("untimed_layout_audit")
    binary=read(folder/"drain.json")["base"]["symbols"]["stream"]
    ledger=read(folder/"stage_ledger.json")
    table=stamp(ledger["sources"]["safe"]["pv_dispatch"]["per_layer"])
    items=d["samples"]
    assert len(items) in (24*8,96*8)
    records=[]
    for j,meta in enumerate(expected_inputs(ledger,len(items)//48)):
        row=dict(meta=meta,arms=[])
        for arm,entry in zip(assignment(j),items[8*j:8*(j+1)]):
            assert all(entry[k]==v for k,v in meta.items())
            cfg=dispatch_sample(entry)
            assert cfg["policy"]==29 and stamp(cfg["per_layer"])==table
            assert cfg["targeted"]==8 and cfg["merge"]==1 and cfg["bind_rows"]
            assert int(cfg.get("guard_overlap",0))==arm
            assert entry["graph_replays"]==127 and entry["qk_calls"]==192
            validate_history(entry,binary)
            row["arms"].append(dict(early=arm,async_copies=entry["async_copies"],
                seconds=[entry[t] for t in METRICS],first=entry["first_token_hash"],
                tokens=entry["output_token_sha256"],correct=entry["score"]["correct"],
                repairs=[entry["prefill_repair_copy"]["windows"].get(str(k*8192),0)
                         for k in range(1,5)]))
        records.append(row)
    return dict(board=board,source=sha256(raw.read_bytes()).hexdigest(),binary=binary,
                table=table,records=records,summary=compute(records))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    result=analyze(a.raw)
    write(a.out,result)
    print(result["summary"])
