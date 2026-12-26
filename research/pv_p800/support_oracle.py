"""Coverage brackets for a contiguous run vs. two disjoint runs.

The upper bound drops cross-domain agreement on positions after filtering
impossible choices. A feasible lower bound uses the same positions in all
domains and the pessimistic denominator. Both use actual per-row panel
cross terms measured on the seven non-scored calibration workloads.
"""
import argparse
import functools
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from interval_oracle import optimum, contexts
from stress_fit import TRAIN

THRESHOLD=.004
CAP=.006


@functools.lru_cache(None)
def cuts(n,kind):
    a=[(0,0,0,0)]
    if kind=="legacy":
        a.extend((i,i+w,0,0) for i in (0,2,4,8,12,16,20,24,28,32)
                 for w in (2,3,4,6,8,10,12,16,20,24,28,32) if i+w<=n)
    elif kind in ("dense","two"):
        a.extend((i,j,0,0) for i,j in itertools.combinations(range(n+1),2))
        if kind=="two":
            a.extend(itertools.combinations(range(n+1),4))
    else:
        raise ValueError(kind)
    pos=np.asarray(a,dtype=np.int32)
    length=pos[:,1]-pos[:,0]+pos[:,3]-pos[:,2]
    order=length.argsort(kind="stable")
    return pos[order],length[order]


def quadratic(mat,pos):
    """Prefix integrals of Gram matrices. Include both cross rectangles."""
    q=np.pad(mat.cumsum(-1).cumsum(-2),[(0,0)]*(mat.ndim-2)+[(1,0),(1,0)])
    i,j,k,l=pos.T
    def rect(a,b,c,d):
        return (q[...,b,d]-q[...,a,d])-(q[...,b,c]-q[...,a,c])
    val=rect(i,j,i,j)
    val+=rect(k,l,k,l)
    val+=rect(i,j,k,l)
    val+=rect(k,l,i,j)
    return np.maximum(0.,val)


def solve(lo,hi,energy,count,loose,kind):
    n=lo.shape[-1]
    pos,length=cuts(n,kind)
    # Cost axis is (heads, candidate, domain).
    lower=quadratic(lo,pos).transpose(1,2,0)
    upper=quadratic(hi,pos).transpose(1,2,0)
    layer=energy.sum(1)*THRESHOLD**2
    group=energy.T*CAP**2
    limit=np.minimum(layer,group)
    assert (limit>0).all()
    lower=np.maximum(0.,lower-1e-10*limit[:,None,:])
    upper=upper+1e-10*limit[:,None,:]
    upper[:,0]=0.
    blocked=(loose>0).any(0)
    upper[blocked,1:]=1e60
    sparse=(count<1024).any(0)
    lower[sparse,1:]=upper[sparse,1:]=1e60
    # For each head and cardinality, minimize each domain separately.
    starts=np.flatnonzero(np.r_[True,np.diff(length)>0])
    values=length[starts]
    lower[(lower>limit[:,None,:]).any(2)]=1.e60
    relaxed=np.minimum.reduceat(lower,starts,axis=1)
    upper_count,_=optimum(values,relaxed/layer)
    # Select one concrete candidate per (head, cardinality) *jointly*.
    ratio=upper/np.minimum(layer*.25,group)[:,None,:]
    quality=ratio.max(-1)+ratio.mean(-1)*1.e-5
    quality[(upper>limit[:,None,:]).any(2)]=1.e90
    selected=np.stack([quality[:,start:end].argmin(1)+start
                       for start,end in zip(starts,np.r_[starts[1:],len(pos)])],axis=1)
    representative=upper[np.arange(4)[:,None],selected]
    feasible=(representative<=group[:,None,:]).all(-1)
    lower_count,take=optimum(values,representative/layer,feasible)
    chosen=selected[np.arange(4),take]
    assert lower_count==length[chosen].sum() and lower_count<=upper_count
    used=upper[np.arange(4),chosen]
    assert (used<=limit).all() and (used.sum(0)<=layer+1.e-24).all()
    return dict(optimistic=upper_count,feasible=lower_count,indices=pos[chosen].tolist(),
                max_layer=float(np.sqrt((used.sum(0)/energy.sum(1)).max())),
                max_head=float(np.sqrt((used/energy.T).max())))


def load(root,sources):
    records={}
    diagnostics={}
    for t in TRAIN:
        path=root/("forms-"+t)
        data=json.loads((path/"bounds.json").read_bytes())
        assert data["banks"]==32 and data["source"]==sources[t]
        stats=data["rows"]
        assert set(map(int,stats))==set(range(96,192))
        records[t]=stats
        diagnostics[t]=dict(source=data["source"],digest=hashlib.sha256((path/"bounds.json").read_bytes()).hexdigest(),
                            checked=sum(v["checked"] for v in stats.values()),
                            loose=sum(sum(v["loose"]) for v in stats.values()),
                            violation=max(v["violation"]for v in stats.values()))
    return records,diagnostics


def read(root,records,i):
    n=24 if i<144 else 37
    forms=[]
    for t in TRAIN:
        payload=(root/("forms-"+t)/f"{i}.bin").read_bytes()
        assert hashlib.sha256(payload).hexdigest()==records[t][str(i)]["digest"]
        forms.append(np.frombuffer(payload,dtype="<f8").reshape(4,3,n,n))
    stack=np.stack(forms)
    assert np.isfinite(stack).all()
    def meta(label):
        return np.array([records[t][str(i)][label]for t in TRAIN])
    return stack[:,:,0],stack[:,:,2],meta("energies"),meta("counts"),meta("loose")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--controls",type=Path)
    a=p.parse_args()
    original=a.controls or a.root
    source={t:hashlib.sha256((original/(t+".json")).read_bytes()).hexdigest()for t in TRAIN}
    records,diagnostics=load(a.root,source)
    report=dict(domains=TRAIN,diagnostics=diagnostics,relative_l2=THRESHOLD,per_kv=CAP,
                heads=4,shapes={},methods={})
    for kind in ("legacy","dense","two"):
        report["shapes"][kind]=[len(cuts(n,kind)[0])-1 for n in (24,37)]
        estimates=[]
        for idx in range(96,192):
            bounds=solve(*read(a.root,records,idx),kind)
            estimates.append(bounds)
            print("BUDGET",kind,idx,bounds["feasible"],bounds["optimistic"],flush=True)
        summary={k:contexts([r[k] for r in estimates]) for k in ("feasible","optimistic")}
        report["methods"][kind]=dict(summary=summary,selection=estimates)
        print(kind,[(name,[v["panels"]for v in val.values()])for name,val in summary.items()],flush=True)
    a.out.write_bytes((json.dumps(report,separators=(",",":"),allow_nan=False)+"\n").encode())


if __name__=="__main__":
    main()
