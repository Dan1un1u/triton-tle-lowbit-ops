"""Describe the rare large changes between locked R44 and R51.

Stratifying by output difference is post hoc. Never use these thresholds
as an inference policy, a test of significance or a new performance claim.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from audit import read


def analyze(root):
    rows=[]
    sources=json.loads((root/"joint56.json").read_bytes())["proof"]["logs"]
    for filename in sources:
        for sample in read(root/filename)[1]:
            pv=sample["worker"]["pv"]
            for ctx,vals in pv["joint"]["values"].items():
                for i,(nm,_,ed,eb,_,er,n44) in enumerate(vals):
                    rows.append((sample["index"],int(ctx),pv["used"][ctx][i],er,n44,
                                 (er/n44)**.5,(ed/nm)**.5,(eb/nm)**.5))
    assert len(rows)==len({row[:3] for row in rows})==384*135
    a=np.asarray(rows)
    def describe(x):
        delta=x[:,7]-x[:,6]
        i=int(delta.argmin())
        return dict(n=len(x),inputs=len(set(x[:,0])),better=int((delta<0).sum()),
                    worse=int((delta>0).sum()),same=int((delta==0).sum()),
                    before=float(x[:,6].mean()),after=float(x[:,7].mean()),
                    sse_fraction=float(x[:,3].sum()/a[:,3].sum()),
                    max_improvement=float(-delta.min()),max_delta=float(delta.max()),
                    best_case=dict(index=int(x[i,0]),context=int(x[i,1]),layer=int(x[i,2]),
                                   before=float(x[i,6]),after=float(x[i,7])))
    return dict(exploratory=True,all=describe(a),
                above_0p01_percent=describe(a[a[:,5]>.0001]),above_0p1_percent=describe(a[a[:,5]>.001]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--data",type=Path,default=Path(__file__).resolve().parent/"evidence")
    a=p.parse_args()
    a.out.write_bytes((json.dumps(analyze(a.data),indent=2,allow_nan=False)+"\n").encode())
