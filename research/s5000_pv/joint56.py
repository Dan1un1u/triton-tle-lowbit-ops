"""Compare four PV paths under the exact same upstream hidden states.

Only mixed (45 x 3) calls enter the incremental precision contrasts. Compare
all 192 calls separately with proof_chain.py. The metrics are squared error
and norm sums on device over all 8192 x 32 x 128 BF16 output elements.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from audit import read
from layer_audit import summary,exceedances
from proof_chain import audit,sha

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"evidence"
MODES=("matched_vs_frozen","r44_vs_frozen","r44_vs_matched","r51_vs_matched",
       "r51_vs_frozen","r51_vs_r44")


def analyze(logs,op,ir,calibration=None):
    proof=audit(op,logs,ir,True)
    assert proof["n"] in (48,384)
    metrics={k:[] for k in MODES}
    events=[]
    for path in logs:
        h,rows=read(path)
        assert h["joint56"] and h["layer_audit"]
        info=h["dispatch"]["joint_budget"]
        assert info["calibrator"]==sha(ROOT/"prefix51.py")
        assert info["contexts"]==135 and info["pytorch_contexts"]==15
        assert info["fp8"]==proof["identity"]["fp8"] and info["maximum"]<.01
        if calibration is None:
            assert info["gpu"]==sha(DATA/"prefix51.json") and info["cpu"]==sha(DATA/"cpup51.json")
        else:
            from prefix_cpu51 import evidence
            assert info==evidence(calibration,h["dispatch"]["pv"])
        for row in rows:
            pv=row["worker"]["pv"]
            j=pv["joint"]
            assert set(j["values"])==set(pv["scan"])
            for ctx,layer,name in j["captures"]:
                events.append(dict(log=path.name,index=row["index"],context=ctx,layer=layer,subdir=name))
            for key,vals in j["values"].items():
                assert len(vals)==45 and all(len(x)==7 for x in vals)
                for i,data in enumerate(vals):
                    assert all(math.isfinite(x) and x>=0 for x in data)
                    layer=pv["used"][key][i]
                    e,n=pv["scan"][key][i]
                    nm,em,ed,eb,ef,er,n44=data
                    assert min(n,nm,n44)>0 and e>=0
                    for label,(a,b) in zip(MODES,((em,n),(e,n),(ed,nm),(eb,nm),(ef,n),(er,n44)),strict=True):
                        metrics[label].append(dict(index=row["index"],domain=row["domain"],fp8=True,
                            layer=layer,context=int(key),err=a,norm=b,l2=math.sqrt(a/b)))
    out={}
    def desc(items):
        return dict(**summary(items),exceeded=exceedances(items))
    for mode,items in metrics.items():
        assert len(items)==135*proof["n"]
        out[mode]=dict(**desc(items),by_context={
            k:desc([x for x in items if x["context"]==k]) for k in (16384,24576,32768)})
    assert out["r44_vs_frozen"]["global_l2"]==proof["summary"]["fp8"]["global_l2"]
    a,b=([x["l2"] for x in metrics[k]] for k in ("r44_vs_matched","r51_vs_matched"))
    change=np.asarray(b)-np.asarray(a)
    effect=dict(better=int((change<0).sum()),unchanged=int((change==0).sum()),
                worse=int((change>0).sum()),rms=float(np.sqrt((change**2).mean())),
                maximum_increase=float(change.max()),maximum_decrease=float(-change.min()))
    return dict(proof=proof,active=out,extra_error_r51_vs_r44=effect,device_captures=events)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("op",type=Path)
    parser.add_argument("ir",type=Path)
    parser.add_argument("logs",nargs="+",type=Path)
    parser.add_argument("--calibration",type=Path,help="Personal R51 pairs.json and cpu.json directory")
    p=parser.parse_args()
    d=analyze(p.logs,p.op,p.ir,p.calibration)
    p.out.write_bytes((json.dumps(d,allow_nan=False,indent=2)+"\n").encode())
    for k,u in d["active"].items():
        print(k,u["n"],u["global_l2"],u["at_least_one_percent"],u["peak"]["l2"])
    print(len(d["device_captures"]),"captured")
