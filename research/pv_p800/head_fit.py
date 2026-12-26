"""Static query-group admission with robust multi-context envelopes.

Collapse a predeclared set of unscored calibration prompts, never scored cases.
Minimize worst-case normalized distortion for each number of accepted tiles.
The objective upper bounds aggregate squared distortion over the calibration
observations, NOT over unseen requests. The holdouts never participate in fit.
"""
import argparse
import json
from pathlib import Path
import numpy as np

FIT=("live-tensors","calibrate-memo","calibrate-program")
EVAL=("calibrate-stream","calibrate-repeat")
SKIP=(2,4,10,14,18,22)


def dataset(paths):
    records={}
    groups=options=None
    for path in paths:
        d=json.loads(path.read_bytes())
        if groups is None:
            groups,options=d["groups"],d["options"]
        assert groups==d["groups"] and options==d["options"]
        for fam,obs in d["rows"].items():
            block=records.setdefault(fam,{})
            for i,item in obs.items():
                assert int(i) not in block
                block[int(i)]=item
    assert options[0]==0 and options[-1]<=24
    return records,np.asarray(options,dtype=int),groups


def summary(rows,opts,caps):
    dom=[]
    for name,data in rows.items():
        sse=ref=0.
        points=[]
        for j,v in sorted(data.items()):
            if j%48 in SKIP:
                continue
            x=np.asarray(v).reshape(32,len(opts))
            k=caps[j%48].flatten()
            d=np.searchsorted(opts,k)
            assert (opts[d]==k).all()
            err=np.where(d>0,x[np.arange(32),d],0.)
            sse+=err.sum()
            ref+=x[:,0].sum()
            points.append((float((err.sum()/x[:,0].sum())**.5),j))
        dom.append((name,dict(n=len(points),l2=float((sse/ref)**.5),peak=max(points),
                              failures=[i for r,i in points if r>=.01])))
    return dict(dom)


def solve(row,opts,width,tol,hlim,cap,sort=False):
    # Each of six rows contains 32 head energies and sampled error energies.
    ref=row[...,:1]
    den=ref.sum(1,keepdims=True)
    err=row.copy()
    err[...,0]=0.
    err=np.maximum.accumulate(err,axis=2)
    admissible=((err<=ref*hlim*hlim)&(ref>0)).all(axis=0)
    admissible[:,0]=True
    admissible[:,opts>cap]=False
    perm=np.arange(32)
    # Pair heads with similar admissible lengths without crossing KV groups.
    if sort:
        limits=(admissible*opts[None,:]).max(1)
        cost=(err/den).max(0).sum(-1)
        perm=np.concatenate([h*8+np.lexsort((cost[h*8:h*8+8],-limits[h*8:h*8+8])) for h in range(4)])
    risk=(err[:,perm,:]/den).reshape(len(row),-1,width,len(opts)).sum(2).max(0)
    risk[~admissible[perm].reshape(-1,width,len(opts)).all(1)]=np.inf
    state={0:(0.,[])}
    for group in risk:
        table={}
        for k,loss in zip(opts.tolist(),group.tolist()):
            if loss>tol**2:
                continue
            for n,(old,choices) in state.items():
                c=old+loss
                if c<=tol**2 and (n+k not in table or c<table[n+k][0]):
                    table[n+k]=(c,choices+[k])
        state=table
    budget=np.repeat(state[max(state)][1],width)
    return budget[np.argsort(perm)],perm


def fit(rows,opts,width,tol,hlim,cap,sort,domains=FIT):
    caps=np.zeros((48,32),dtype=int)
    per=np.tile(np.arange(32),(48,1))
    for layer in range(48):
        if layer in SKIP:
            continue
        x=np.asarray([rows[d][b+layer] for d in domains for b in (96,144)]).reshape(-1,32,len(opts))
        caps[layer],per[layer]=solve(x,opts,width,tol,hlim,cap,sort)
    return caps,per


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path,nargs="+")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--fit-only",action="store_true")
    p.add_argument("--probe-plan",type=Path,help="Write one static candidate for head_probe.py")
    a=p.parse_args()
    rows,opts,groups=dataset(a.inputs)
    keep=FIT if a.fit_only else FIT+EVAL
    rows={k:rows[k] for k in keep}
    expected={i for i in range(96,192) if i%48 not in (2,4,10,14,22)}
    assert all(set(case)==expected for case in rows.values()),"Incomplete calibration"
    report=dict(fit=FIT,holdout=keep[3:],excluded=SKIP,groups=groups,options=opts.tolist(),plans={})
    for tol,hlim,cap in [(.005,.012,16),(.006,.02,24),(.007,.032,24),(.006,2.,24)]:
        for width,sort in [(8,False),(4,False),(2,False),(2,True),(1,False)]:
            caps,per=fit(rows,opts,width,tol,hlim,cap,sort)
            check=summary(rows,opts,caps)
            active=[i for i in range(48) if i not in SKIP]
            rec=dict(width=width,sort=sort,tol=tol,head_limit=hlim,cap=cap,metrics=check,
                     mean=float(caps[active].mean()),caps=caps.tolist(),permutation=per.tolist())
            name=f"{int(tol*1000)}_{int(hlim*1000)}_{width}"+("_sorted" if sort else "")
            report["plans"][name]=rec
            print(name,round(rec["mean"],3),*[f'{q["peak"][0]*100:.3f}%/{len(q["failures"])}' for q in check.values()])
    if a.probe_plan:
        selected=report["plans"]["6_20_2_sorted"]
        a.probe_plan.write_bytes((json.dumps({k:selected[k] for k in ("caps","permutation")})+"\n").encode())
    a.output.write_text(json.dumps(report,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
