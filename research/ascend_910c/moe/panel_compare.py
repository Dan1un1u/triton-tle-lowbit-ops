"""Paired request statistics. Reads only anonymized outputs of score_panel.py."""
import json
from pathlib import Path
from argparse import ArgumentParser

import numpy as np

NAMES=("prefill","decode","wall")


def summary(files, repeats=6000, seed=910):
    raw={k:json.loads(Path(v).read_bytes()) for k,v in files.items()}
    assert len(raw)>=2 and "bf16" in raw
    reference=raw["bf16"]
    panel=reference["panel"]
    domains=panel["domains"]
    n=panel["last"]-panel["first"]
    assert n>0 and n%len(domains)==0
    index=np.arange(panel["first"],panel["last"])
    rows={}
    times={}
    em={}
    sub={}
    out={}
    for k,r in raw.items():
        assert all(r["panel"][f]==panel[f] for f in
                   ("questions","key","tokenizer","start","first","last","historical","domains"))
        assert all(r[f]==reference[f] for f in ("board","scorers","trajectory","fields"))
        assert r["arm"]==k
        rows[k]=s=sorted(r["pairs"])
        assert [a[0] for a in s]==index.tolist()
        assert [a[1] for a in s]==[domains[t%len(domains)] for t in index]
        times[k]=np.array([a[5:8] for a in s],dtype=float)
        assert np.isfinite(times[k]).all() and (times[k]>0).all()
        em[k]=np.array([a[2] for a in s],dtype=int)
        sub[k]=np.array([a[3] for a in s],dtype=int)
        assert np.isin(em[k],[0,1]).all() and np.isin(sub[k],range(9)).all()
        out[k]=np.array([a[4] for a in s])
    groups={d:np.where(index%len(domains)==i)[0] for i,d in enumerate(domains)}
    # Same documents in each resample, independent sampling *within each task*.
    g=np.random.default_rng(seed)
    z=np.column_stack([g.choice(p,(repeats,len(p))) for p in groups.values()])
    result=dict(board=reference["board"],panel=panel["questions"],samples=n,domains=domains,
                repeats=repeats,seed=seed,arms={},contrasts={})
    def ci(v):
        return np.percentile(v,[2.5,97.5]).tolist()
    for k,r in raw.items():
        t=times[k]
        d={domain:int(em[k][p].sum()) for domain,p in groups.items()}
        a=dict(median_ms=dict(zip(NAMES,np.median(t,axis=0).tolist())),
               mean_ms=dict(zip(NAMES,t.mean(axis=0).tolist())),
               p95_ms=dict(zip(NAMES,np.percentile(t,95,axis=0).tolist())),
               correct=d,total=int(em[k].sum()),macro_em_pct=float(em[k].mean()*100),
               record_items=int(sub[k][groups["records"]].sum()),
               memory_bytes=r["peak_memory"],reverse=r["panel"]["reverse"])
        ordinal=panel["start"]+index//len(domains)
        original=(ordinal>=16)&(ordinal<80)
        for name,mask in (("original",original),("additional",~original)):
            if mask.any():
                a[name]=dict(correct=int(em[k][mask].sum()),n=int(mask.sum()))
        result["arms"][k]=a
    for k in raw:
        for b in raw:
            if k==b or b not in ("bf16","w8a8","base") or k=="bf16":
                continue
            delta=em[k]-em[b]
            x=dict(answer_identical=int((out[k]==out[b]).sum()),
                   wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                   quality_pp=float(delta.mean()*100),quality_ci95=ci(delta[z].mean(1)*100))
            for j,name in enumerate(NAMES):
                base=times[b][:,j]
                cur=times[k][:,j]
                gain=base-cur
                x[name]=dict(median_ratio=float(np.median(base)/np.median(cur)),
                             ratio_ci95=ci(np.median(base[z],axis=1)/np.median(cur[z],axis=1)),
                             paired_delta_ms=float(np.median(gain)),
                             delta_ci95=ci(np.median(gain[z],axis=1)),
                             faster=int((gain>0).sum()),mean_ratio=float(base.mean()/cur.mean()))
            result["contrasts"][k+"/"+b]=x
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    p=ArgumentParser(description=__doc__)
    p.add_argument("files",nargs="+",help="arm=path")
    args=p.parse_args()
    print(json.dumps(summary(dict(x.split("=",1) for x in args.files)),indent=2))
