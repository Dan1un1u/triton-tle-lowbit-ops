"""Recompute the 48-layer operator check from paired S5000 replays.

Sum medians over fixed layer/length combinations. The intervals only cover
timing noise within this real prompt. No resampling of layers or prompts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from contract_suite import validate
from stage35 import stat

KEYS=("fp16_gather","fp16_paged","matched","r44","r44_cold","r51")
CONTEXTS=(8192,16384,24576,32768)
HERE=Path(__file__).resolve().parent


def inspect(measurements,standard,budget):
    assert validate(standard)<.01 and validate(budget)<.01
    assert standard["proof"]==budget["proof"]==measurements["proof"]
    assert budget["prefix_budget"]==measurements["calibrator"]==hashlib.sha256((HERE/"prefix51.py").read_bytes()).hexdigest()
    assert not standard.get("prefix_budget")
    assert len(measurements["cases"])==len(standard["cases"])==len(budget["cases"])==192
    assert measurements["trials"]==60 and measurements["warmup"]==6
    parts={ctx:[] for ctx in CONTEXTS}
    for num,(v,old,new) in enumerate(zip(measurements["cases"],standard["cases"],budget["cases"],strict=True)):
        layer,ctx=v["layer"],v["context"]
        assert (layer,ctx)==(num//4,CONTEXTS[num%4])
        active=ctx!=8192 and layer not in (4,14,45)
        assert v["fp8"]==active
        for tag,h in (("q",32),("k",4),("v",4)):
            c=v["carrier"][tag]
            assert 0<=c["zero"]<=c["count"]<=c["elements"]==8192*h*128
            assert 0<=c["peak"]<=2.**-14 and 0<=c["l2"]<.01
        keys=KEYS if ctx>16384 else (*KEYS[:4],"r51")
        if not active:
            keys=KEYS[:3]
        assert set(v["digests"])==set(keys[2:])==set(v["vs_matched_l2"])
        for ref,name in ((old,"r44"),(new,"r51")):
            assert ref["layer"]==layer and ref["context"]==ctx and (ref["kind"]=="pv")==active
            assert ref["output_sha256"]==v["digests"][name if active else "matched"],(layer,ctx,name)
        if active and ctx>16384:
            assert v["digests"]["r44_cold"]==v["digests"]["r44"]
        assert set(v["raw_ms"])==set(v["median_ms"])==set(keys)
        raw=np.array([v["raw_ms"][name] for name in keys])
        assert raw.shape==(len(keys),60) and np.isfinite(raw).all() and raw.min()>0
        median=np.median(raw,axis=1)
        assert np.allclose(median,[v["median_ms"][name] for name in keys])
        # Protected arms execute the same FP16 PV. At 16K all paths
        # calibrate in the measured region and there is no cached alternative.
        cols=[keys.index(name) if name in keys else keys.index("r44" if active else "matched") for name in KEYS]
        parts[ctx].append(raw[cols])
    return parts


def analyze(trial,standard,budget,draws=20000):
    vals=[json.loads(p.read_bytes()) for p in (trial,standard,budget)]
    parts=inspect(*vals)
    result=dict(gpu=vals[0]["board"],pairs=30,draws=draws,seed=661,
                raw=hashlib.sha256(trial.read_bytes()).hexdigest(),
                contract_matches=192,by_context={})
    result["carrier"]={}
    for tag in "qkv":
        cs=[v["carrier"][tag] for v in vals[0]["cases"]]
        result["carrier"][tag]={key:sum(c[key] for c in cs) for key in ("count","elements","zero")}
        result["carrier"][tag].update(max_l2=max(c["l2"] for c in cs),peak=max(c["peak"] for c in cs))
    assert draws>=100
    rng=np.random.default_rng(661)
    def table(data,errors):
        totals=data.sum(0)
        medians={name:float(x) for name,x in zip(KEYS,totals,strict=True)}
        oracle=np.minimum(data[:,0],data[:,1])
        indices=[3,4,5]
        speed={KEYS[j]:stat(totals[0]/totals[j],errors[:,0]/errors[:,j]) for j in indices}
        return dict(calls=len(data),sum_ms=medians,gather_faster=int((data[:,0]<data[:,1]).sum()),
                    vs_gather=speed,vs_fastest={KEYS[j]:float(oracle.sum()/totals[j]) for j in indices},
                    r44_fast_count=int((oracle/data[:,3]>=1.2).sum()),
                    min_max=(float((oracle/data[:,3]).min()),float((oracle/data[:,3]).max())))
    all_med=[]
    all_boot=np.zeros((draws,len(KEYS)))
    for ctx in CONTEXTS:
        arr=np.array(parts[ctx])
        assert arr.shape==(48,6,60)
        medians=np.median(arr,axis=2)
        boot=np.zeros_like(all_boot)
        # Draw complete forward/reverse pairs within a case. Obtain the
        # middle order statistics from counts, without a giant take().
        for x in arr:
            count=rng.multinomial(30,np.full(30,1/30),size=draws).astype(np.int16)
            for j in (0,3,4,5):
                order=np.argsort(x[j])
                cumulative=np.cumsum(count[:,order//2],axis=1,dtype=np.int16)
                first=(cumulative>=30).argmax(1)
                second=(cumulative>=31).argmax(1)
                boot[:,j]+=(x[j,order[first]]+x[j,order[second]])/2.
        all_med.append(medians)
        all_boot+=boot
        result["by_context"][str(ctx)]=table(medians,boot)
    result["all"]=table(np.vstack(all_med),all_boot)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for opt in ("trial","standard","budget","out"):
        p.add_argument(opt,type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("requires assertions")
    z=analyze(args.trial,args.standard,args.budget)
    args.out.write_bytes((json.dumps(z,indent=2,allow_nan=False)+"\n").encode())
    print("Checked 192 layer blocks with each contract")
    for k,r in {**z["by_context"],"all":z["all"]}.items():
        print(k,r["sum_ms"],r["vs_gather"]["r44"],r["r44_fast_count"])
