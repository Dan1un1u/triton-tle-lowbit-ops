"""Offline identifiability and protection budgets on the 36 calibration cases.

No request from the extended evaluation enters this calculation. The score
estimators require offline reference moments and are not runtime predictors.
A selected head restores both operands, replacing D by A for that head.
"""
import argparse
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).parent
SOURCE=("sens31","sens131","typ31")


def analyze(evidence):
    rows=[]
    files={}
    for prompt in SOURCE:
        path=evidence/(prompt+".jsonl.gz")
        files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        with gzip.open(path) as f:
            block=[json.loads(s) for s in f]
        assert len(block)==12
        for x in block:
            assert x["n"]==256 and x["phase"]==0 and len(x["heads"])==32
            assert all(i==h["head"] for i,h in enumerate(x["heads"]))
            def col(key):
                return np.array([h[key] for h in x["heads"]])
            ref=col("ref").sum()
            energy=col("D")
            assert ref>0 and (energy>=0).all()
            log={"sample":prompt,"layer":x["layer"],"ctx":x["ctx"]}
            for key in ("B","C","D","renorm","no_center_P","interaction"):
                log[key]=math.sqrt(col(key).sum()/ref)
                assert abs(log[key]-x["l2"][key])<1e-9
            log["root_sum_squares"]=math.hypot(log["B"],log["C"])
            log["incl_covariance"]=math.sqrt((col("B")+col("C")+2*col("BC_dot")).sum()/ref)
            assert abs(log["D"]-log["incl_covariance"])<=log["interaction"]+1.e-9
            log["v_share"]=log["C"]**2 / log["root_sum_squares"]**2
            log["fp8_zero_fraction"]=col("fp8_zero").sum()/col("codes").sum()
            log["fp32_zero_fraction"]=col("raw_zero").sum()/col("codes").sum()
            log["mass_drift_rms"]=x["rms_mass"]
            log["lost_mass_rms"]=x["rms_lost"]
            log["concentration_rms"]=math.sqrt(col("concentration").sum()/(32*x["n"]))
            log["heads_over_one"]=int((energy>=1.e-4*col("ref")).sum())
            log["head_energy"]=energy.tolist()
            log["ref"]=ref
            rows.append(log)
    assert len(rows)==36
    def vec(key):
        return np.array([x[key] for x in rows])
    def stats(v):
        return dict(zip(("min","median","max"),[float(x)for x in np.quantile(v,[0,.5,1])]))
    checks={}
    for key in ("root_sum_squares","incl_covariance","B","C","renorm"):
        z=vec(key)
        y=vec("D")
        checks[key]=dict(absolute_delta=stats(np.abs(y-z)),relative_delta=stats(np.abs(y/z-1)),
                         over_1pct=int((z>=.01).sum()),false_low=int(((y>=.01)&(z<.01)).sum()),
                         false_high=int(((y<.01)&(z>=.01)).sum()))
    diagnostics={key:stats(vec(key)) for key in ("v_share","fp8_zero_fraction","fp32_zero_fraction",
                  "interaction","mass_drift_rms","lost_mass_rms","concentration_rms","heads_over_one")}
    layers={}
    for layer in sorted(set(vec("layer").tolist())):
        idx=vec("layer")==layer
        energy=vec("head_energy")[idx]
        ref=vec("ref")[idx]
        # Report also the best common KV subset across all selected prompts
        # and contexts. Only 16 masks; exact enumeration. This is an oracle.
        groups=energy.reshape(-1,4,8).sum(-1)
        subsets=[]
        for size in range(5):
            def score(sub):
                other=[j for j in range(4) if j not in sub]
                return float(np.sqrt(groups[:,other].sum(1)/ref).max())
            peak,best=min((score(t),t)for t in itertools.combinations(range(4),size))
            subsets.append(dict(size=size,best=best,worst=peak))
        # Test the opposite-prompt group for multiply observed layers.
        transfer=[]
        prompts=vec("sample")[idx]
        if len(set(prompts))>1:
            for name in sorted(set(prompts)):
                train=prompts!=name
                scores=[]
                for g in range(4):
                    a=np.sqrt(np.delete(groups,g,axis=1).sum(1)/ref)
                    scores.append((a[train].max(),g,a[~train].max()))
                train_worst,g,test_worst=min(scores)
                transfer.append(dict(excluded=name,head=g,observed=float(train_worst),test=float(test_worst)))
        layers[layer]=dict(n=int(idx.sum()),oracle=subsets,held_out_prompt=transfer)
    return dict(inputs=files,diagnostic_only=True,n=len(rows),cutoff=.01,
                actual_over=int((vec("D")>=.01).sum()),estimators=checks,diagnostics=diagnostics,
                layers=layers,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--evidence",type=Path,default=HERE/"evidence")
    a=p.parse_args()
    z=analyze(a.evidence)
    a.file.write_bytes((json.dumps(z,allow_nan=False,indent=2)+"\n").encode())
