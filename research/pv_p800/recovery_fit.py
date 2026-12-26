"""Price a scalar change in the matrix recovery coefficient, not a second rounding.

Use the 7 archived *non-scored* calibration prompts. Joint alternatives can
choose a different gain per layer or per head. The latter is an upper bound
for this discrete family. Its control path has not been timed.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

from recovery_gain import RATIOS
from peak_envelope import CRITERIA, TRAIN, BASE, load, audit_plan, select
from fit_saturated import plan


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_curves(prior,root,target,env):
    old=load(prior,TRAIN)
    assert old[1]==env["source"][str(target)]
    data=[]
    ids={}
    for tag in TRAIN:
        path=root/(tag+".json")
        obj=json.loads(path.read_bytes())
        assert obj["target"]==target and obj["integer_dots"] and obj["banks"]==32
        assert obj["ratios"]==list(RATIOS)
        assert sorted(map(int,obj["rows"]))==list(range(96,192))
        assert obj["lengths"]==json.loads((prior/(tag+".json")).read_bytes())["lengths"]
        data.append(obj["rows"])
        ids[tag]=dict(file=digest(path),inputs=sha256("".join(
          obj["rows"][str(i)]["input"] for i in range(96,192)).encode()).hexdigest())
    blocks=[]
    for i in range(96):
        choices,n,energy,cost=old[0][i]
        rows=[d[str(96+i)]["heads"] for d in data]
        assert np.array_equal(n,[[h["rows"] for h in heads] for heads in rows])
        for k,ref in (("energy",energy),("loss",cost[:,:,1:])):
            assert np.allclose([[h[k] for h in heads] for heads in rows],ref,rtol=1.e-7,atol=1.e-12)
        curves=np.array([[h["curve"] for h in heads] for heads in rows],dtype=float)
        assert np.isfinite(curves).all() and curves.min()>=0.
        assert np.allclose(curves[:,:,RATIOS.index(1.),:],cost[:,:,1:],rtol=3.e-6,atol=1.e-10)
        blocks.append((choices,n,energy,curves))
    return ids,blocks


def pick(data,ratios):
    cols,n,e,c=data
    values=np.concatenate([np.zeros((*n.shape,1)),*(c[:,:,i] for i in ratios)],axis=2)
    return [cols[0]]+cols[1:]*len(ratios),n,e,values


def compare(prior,root,target,env,source):
    items,blocks=check_curves(prior,root,target,env)
    robust=runpy.run_path(str(source))["ADDITIONAL"]
    table=robust[26 if target==127 else 32]
    result=dict(target=target,ratios=list(RATIOS),prior=env["source"][str(target)],
                data=items,budget=CRITERIA,curves=[])
    for i,r in enumerate(RATIOS):
        inputs=[pick(b,[i]) for b in blocks]
        fits=[plan(x) for x in inputs]
        strategy=[[l | (h<<12) for l,h in zip(x["words"],y["words"])] for x,y in zip(fits[:48],fits[48:])]
        stats=audit_plan(inputs,strategy)
        assert stats["training_violations"]==0
        count=[a["active"] for a in fits]
        entry=dict(ratio=r,table=strategy,panels=sum(count),by_layer=count,
            refitted=stats,fixed=audit_plan(inputs,table))
        result["curves"].append(entry)
        print("RATIO",r,"panels",sum(count),"fixed",entry["fixed"]["overall"],flush=True)
    options=list(range(1,len(RATIOS)))
    def upper(b):
        return select(pick(b,options))["panels"]
    both=[upper(b) for b in blocks]
    result["per_head"]=[v if v>2 else 0 for v in both]
    result.update(summarize(result))
    return result


def summarize(result):
    variants=result["curves"]
    assert result["budget"]==CRITERIA and set(result["data"])==set(TRAIN)==set(result["prior"])
    assert result["ratios"]==[v["ratio"] for v in variants]==list(RATIOS)
    assert len(result["per_head"])==96
    for v in variants:
        words=v["table"]
        assert len(words)==48 and all(len(q)==4 for q in words)
        derived=[sum((x>>shift)&63 for x in line) for shift in (0,12) for line in words]
        assert derived==v["by_layer"] and sum(derived)==v["panels"]
        assert all(x==0 or x>2 for x in derived) and v["refitted"]["training_violations"]==0
        assert v["refitted"]["max_layer"]<=CRITERIA["layer"] and v["refitted"]["max_head"]<=CRITERIA["head"]
    chosen=max(variants[1:],key=lambda t:t["panels"])
    opt=[max(row["by_layer"][j] for row in variants[1:]) for j in range(96)]
    assert all(0<=a<=b for a,b in zip(opt,result["per_head"]))
    return dict(global_choice=chosen["ratio"],global_panels=chosen["panels"],
                layer_bound=sum(opt),head_bound=sum(result["per_head"]))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("prior",type=Path)
    p.add_argument("measurements",type=Path)
    p.add_argument("envelope",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--target",type=int,choices=(127,192),default=127)
    p.add_argument("--table",type=Path,default=BASE)
    a=p.parse_args()
    fitted=compare(a.prior,a.measurements,a.target,json.loads(a.envelope.read_bytes()),a.table)
    print(summarize(fitted))
    a.out.write_bytes((json.dumps(fitted,allow_nan=False,indent=2)+"\n").encode())
