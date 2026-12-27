"""Formal per-task speed and position checks. Never mix devices or duplicate samples."""
import hashlib
import json
from pathlib import Path

import numpy as np

from stage35 import validate,stat,TIMES


DATA=Path(__file__).resolve().parent/"evidence"
DRAW=20000
SEED=75261227


def pair(data,label,left,right):
    source=json.loads((data/(label+"-summary.json")).read_bytes())
    def readarm(side):
        row=source["metadata"][side]
        f=data/row["file"]
        assert hashlib.sha256(f.read_bytes()).hexdigest()==row["sha256"]
        h,r=validate(f,source["section"])
        assert row["mode"]==h["mode"] and row["arm"]==h["arm"]
        assert row["gpu"]==h["gpu"]
        return h,r
    (a,r),(b,s)=readarm(left),readarm(right)
    assert b["mode"]=="candidate" and b["arm"]=="portable"
    assert a["gpu"]==b["gpu"] and a["torch"]==b["torch"] and a["vllm"]==b["vllm"]
    assert len(r)==len(s)==source["n"]
    assert all((u["domain"],u["input_hash"])==(v["domain"],v["input_hash"]) for u,v in zip(r,s,strict=True))
    assert len({v["input_hash"] for v in s})==len(s)
    if left=="bf16":
        assert a["mode"]=="frozen" and a["arm"]=="bf16"
    else:
        assert left=="previous" and a["mode"]==left and a["triton"]==b["triton"]
    times=np.array([[[x[t+"_s"]*1000. for t in TIMES] for x in arm] for arm in (r,s)])
    assert times.shape==(2,len(s),3) and np.isfinite(times).all() and times.min()>0
    return b["gpu"],r,s,times


def sample(y,rng):
    # x: [population,2,3]. Each unit is a prompt or a whole rotation cycle.
    x=y.transpose(1,0,2)
    out=np.zeros((DRAW,2,3))
    for start in range(0,DRAW,128):
        rows=rng.integers(0,len(x),size=(min(DRAW-start,128),len(x)))
        out[start:start+len(rows)]=x[rows].mean(1)
    return stat(y[0].mean(0)/y[1].mean(0),out[:,0]/out[:,1]),stat(
        (y[1]-y[0]).mean(0),out[:,1]-out[:,0])


def breakdown(data):
    result={"seed":SEED,"draws":DRAW,"domains":{},"order":{}}
    rng=np.random.default_rng(SEED)
    domain_sampling=rng
    for label in ("stage44","cross44","extra44","solo77"):
        if label=="solo77":
            # Independent stream, retain the original three boards and cyclic comparisons.
            domain_sampling=np.random.default_rng(SEED+1)
            result["solo_seed"]=SEED+1
        board,_,rows,y=pair(data,label,"bf16","candidate")
        summary=result["domains"][label]=dict(board=board,n=len(rows),tasks={})
        for k in ("hotpot","squad","lookup"):
            sl=np.array([v["domain"]==k for v in rows])
            z=y[:,sl]
            ratio=z[0,:,-1]/z[1,:,-1]
            speed,_=sample(z,domain_sampling)
            summary["tasks"][k]=dict(n=len(ratio),speed=speed,
                    over170=int((ratio>=1.70).sum()),over175=int((ratio>=1.75).sum()),
                    min=float(ratio.min()),max_prefill_ms=float(z[1,:,0].max()))
        assert sum(x["n"] for x in summary["tasks"].values())==len(rows)
    for label,period in (("stage44",6),("origin70",2)):
        board,first,second,y=pair(data,label,"previous","candidate")
        assert len(first)%period==0
        positions=np.array([[u["pair_position"],v["pair_position"]] for u,v in zip(first,second,strict=True)])
        order=positions[:,1]<positions[:,0]
        assert all(len(set(map(tuple,s)))==period for s in positions.reshape(-1,period,2))
        assert np.all(order.reshape(-1,period).sum(1)==period//2)
        shifts=y[1]-y[0]
        out=result["order"][label]=dict(board=board,cycles=len(first)//period,cycle_size=period,
            r44_before_ms=shifts[order].mean(0).tolist(),r44_after_ms=shifts[~order].mean(0).tolist(),
            same_tokens=sum(u["output_hash"]==v["output_hash"] for u,v in zip(first,second,strict=True)))
        for size in (period,24 if period==6 else 26):
            assert len(first)%size==0
            out[str(size)]=sample(y.reshape(2,-1,size,3).mean(2),rng)[1]
    return result


if __name__=="__main__":
    packed=breakdown(DATA)
    (DATA/"stability75.json").write_bytes((json.dumps(packed,indent=2,allow_nan=False)+"\n").encode())
    for k,row in packed["domains"].items():
        print(k,[(s,t["n"],t["over170"],t["over175"],t["speed"]["mean"][-1]) for s,t in row["tasks"].items()])
    print(packed["order"])
