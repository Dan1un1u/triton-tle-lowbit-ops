"""Coverage bounds for 1 S8 interval per layer, context and physical KV head.

For a *fixed finite set* of positions, costs are measured on 32 real 64-row
banks per KV head. No surrogate loss or additivity assumption along the
sequence: each interval loss includes its denominator and all cross terms.
Squared losses across heads add because the output coordinates are disjoint.
These are oracle values on calibration samples, never accuracy certification.
"""
from argparse import ArgumentParser
import json
import runpy
from pathlib import Path

import numpy as np

from window_fit import load
from stress_fit import TRAIN


def halves(keys,cost,available):
    """List feasible pairs, longest first. Cost dimensions: 2 x windows x domains."""
    start,end=[np.flatnonzero(row) for row in available]
    a=np.repeat(start,len(end))
    b=np.tile(end,len(start))
    sums=cost[0,a]+cost[1,b]
    ok=np.all(sums<=1.,axis=-1)
    a,b,sums=a[ok],b[ok],sums[ok]
    n=keys[a]+keys[b]
    ix=np.argsort(-n,kind="stable")
    assert len(ix)
    return n[ix],sums[ix],np.stack([a[ix],b[ix]],axis=-1)


def optimum(keys,cost,allowed=None):
    """Exact multiple-choice solution by pairing heads. First visited wins ties.

    Zero length/zero loss for each head is always allowed. 'cost' is squared
    error divided by layer energy and by the squared L2 threshold.
    """
    keys=np.asarray(keys,dtype=np.int64)
    assert cost.ndim==3 and cost.shape[:2]==(4,len(keys))
    assert np.all(np.isfinite(cost)) and np.all(cost>=0.)
    assert keys[0]==0 and np.all(keys>=0) and np.all(cost[:,0]==0.)
    if allowed is None:
        allowed=np.ones(cost.shape[:2],dtype=bool)
    assert allowed.shape==cost.shape[:2] and allowed[:,0].all()
    allowed=allowed & (cost<=1.).all(-1)
    lhs=halves(keys,cost[:2],allowed[:2])
    rhs=halves(keys,cost[2:],allowed[2:])
    if len(lhs[0])>len(rhs[0]):
        a,b=rhs,lhs
    else:
        a,b=lhs,rhs
    maximum=-1
    chosen=None
    for i,base in enumerate(a[0]):
        if base+b[0][0]<=maximum:
            break
        # Only a strictly larger panel count can change the maximum.
        length=int(np.searchsorted(-b[0],base-maximum,side="left"))
        ok=np.flatnonzero((b[1][:length]+a[1][i]<=1.).all(-1))
        if not len(ok):
            continue
        j=ok[0]   # sorted by decreasing length
        maximum=int(base+b[0][j])
        order=(a[2][i],b[2][j]) if a is lhs else (b[2][j],a[2][i])
        chosen=tuple(map(int,np.concatenate(order)))
    assert chosen is not None and sum(keys[i] for i in chosen)==maximum
    selected=cost[np.arange(4),chosen]
    assert np.all((selected[0]+selected[1])+(selected[2]+selected[3])<=1.)
    return maximum,chosen


def contexts(rows):
    out={}
    for i in (0,48):
        block=rows[i:i+48]
        panel_count=sum(block)
        # slot 0 is 24K, i.e. 16K history + an average of 4096.5 live keys.
        visible=16384+i//48*8192+8193/2
        out[str(24576+i//48*8192)]=dict(panels=panel_count,coverage=panel_count*640/(48*4*visible),
                                        active=sum(x>0 for x in block),per_layer=block)
    return out


def profile(blocks,limit,which=None,cap=None,min_rows=None):
    reports=[]
    for idx in range(96):
        choices,n,e,cost=blocks[idx]
        energy=e.sum(1)
        assert (energy>0).all()
        keep=np.arange(len(energy)) if which is None else [which]
        allowed=np.ones(cost.shape[1:],dtype=bool)
        if cap is not None:
            allowed&=np.all(cost[keep]<=e[keep,:,None]*cap**2,axis=0)
        if min_rows is not None:
            allowed[:,1:]&=(n[keep].min(0)>=min_rows)[:,None]
        z=(cost[keep]/(energy[keep,None,None]*limit**2)).transpose(1,2,0)
        t,_=optimum([w for _,w in choices],z,allowed)
        reports.append(t)
    return contexts(reports)


def production(blocks):
    """Read the shipped calibration table, apply the same tiny-window guard.

    Compare only to the finite calibration problem. This is not the measured
    post-repair fraction of outputs depending on an integer result.
    """
    prefill=Path(__file__).resolve().parents[2]/"src/lowbit_ops/backends/kunlun_p800/prefill"
    table=runpy.run_path(str(prefill/"pv_robust.py"))["ADDITIONAL"][26]
    rows=[]
    layers=[]
    heads=[]
    for slot in range(96):
        options,n,energy,cost=blocks[slot]
        words=[(v>>(12*(slot//48)))&4095 for v in table[slot%48]]
        if sum(z&63 for z in words)<=2:
            words=[0]*4
        chosen=[options.index((1+(z>>6),z&63)) for z in words]
        loss=cost[:,np.arange(4),chosen]
        has=np.asarray(chosen)>0
        assert (n[:,has]>=1024).all()
        layers.append(float(np.sqrt((loss.sum(1)/energy.sum(1)).max())))
        heads.append(float(np.sqrt((loss/np.maximum(energy,1.e-20)).max())))
        rows.append(sum(z&63 for z in words))
    assert max(layers)<=.004 and max(heads)<=.006
    return dict(plan=29,layers=max(layers),heads=max(heads),exposure=contexts(rows))


def compute(root):
    data,digests=load(root,TRAIN)
    res=dict(domains=TRAIN,sha=digest_dict(digests),banks=32,units="fractions",thresholds={})
    for limit in (0.004,0.005,0.006,0.008,0.01):
        global_plan=profile(data,limit)
        independent=[profile(data,limit,i) for i in range(len(TRAIN))]
        for item in independent:
            for ctx in global_plan:
                assert all(y>=x for x,y in zip(global_plan[ctx]["per_layer"],item[ctx]["per_layer"]))
        res["thresholds"][str(limit)]=dict(joint=global_plan,
            by_domain={d:r for d,r in zip(TRAIN,independent)})
    res["constrained"]=profile(data,.004,cap=.006,min_rows=1024)
    res["production"]=production(data)
    for ctx,record in res["constrained"].items():
        assert all(a>=b for a,b in zip(record["per_layer"],res["production"]["exposure"][ctx]["per_layer"]))
    return res


def digest_dict(d):
    assert set(d)==set(TRAIN) and all(len(x)==64 for x in d.values())
    return d


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    z=compute(a.root)
    for t,v in z["thresholds"].items():
        for ctx,e in v["joint"].items():
            print(t,ctx,e["panels"],round(e["coverage"],5),
                  round(np.mean([s[ctx]["coverage"] for s in v["by_domain"].values()]),5))
    print("restricted",*(e["panels"] for e in z["constrained"].values()))
    a.out.write_bytes((json.dumps(z,allow_nan=False,separators=(",",":"))+"\n").encode())
