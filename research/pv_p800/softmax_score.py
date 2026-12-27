"""Evaluate a nested precision comparison, given the same integer QK and V."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from omission_score import analyze
from qa_summary import TASKS

AXES=["store","scale16","ew16","pv","output","ew32_control"]



def error_budget(prior, delta, actual, reference, limit=.01):
    """Separate certifiable cases from those requiring the observed cross term.

    The four inputs are squared norms. Always normalize all three deviations
    by the *same* reference. These bounds apply only to the measured vectors
    before the final output cast, not to a redesigned quantizer.
    """
    a,b,c,n=np.asarray([prior,delta,actual,reference], dtype=float)
    assert a.ndim==1 and a.size>0 and (n>0.).all() and np.isfinite(n).all()
    assert limit>0. and all((v>=-1.e-10*n).all() for v in (a,b,c))
    u,v,w=[np.sqrt(np.maximum(x,0.)/n) for x in (a,b,c)]
    assert (np.abs(u-v)<=w+1.e-10).all() and (w<=u+v+1.e-10).all()
    # A tiny indifference band keeps exact threshold ties out of certificates.
    safe=u+v<limit-1.e-12
    miss=np.abs(u-v)>limit+1.e-12
    uncertain=~(safe|miss)
    over=w>=limit
    assert not (safe & over).any() and not (miss & ~over).any()
    count=lambda x:int(np.count_nonzero(x))
    return dict(limit=limit, always_below=count(safe), always_above=count(miss),
                needs_direction=count(uncertain), above_in_uncertain=count(uncertain&over),
                crosses_up=count((u<limit)&over), crosses_down=count((u>=limit)&~over))


def aggregate(rows):
    assert rows
    m=np.asarray([r["gram"] for r in rows],dtype=float)
    den=np.asarray([r["energy"] for r in rows],dtype=float)
    assert m.shape==(len(rows),len(AXES),len(AXES)) and den.shape==(len(rows),3)
    assert np.isfinite(den).all() and (den[:,:2]>0.).all()
    assert np.isfinite(m).all() and np.allclose(m,m.swapaxes(1,2))
    assert (np.linalg.eigvalsh(m)[:,0]>=-1.e-10*den[:,0]).all()
    energy=m[:,:5,:5].sum((1,2))
    def closure(direct):
        assert np.isfinite(direct).all() and (direct>=0).all()
        diff=np.abs(energy-direct)
        denom=np.maximum(np.abs(energy),direct)
        err=np.divide(diff,denom,out=np.zeros_like(diff),where=denom>0.)
        return dict(failures=int((diff>np.maximum(1.e-14,denom*1.e-9)).sum()),
                    max_relative=float(err.max()),worst=rows[int(err.argmax())]["source"])
    closed=closure(den[:,2])
    old=closure(np.array([r["fp32_sub_energy"] for r in rows]))
    assert not closed["failures"]
    assert np.allclose(m[:,3,3],den[:,1]*np.square([r["algorithm_l2"] for r in rows]),
                       atol=1.e-13,rtol=1.e-5)
    assert all(0<=r["l2"]<.01 and r["checked"]==8192*32*128 for r in rows)
    assert all(0<=r["repaired"]<=8192*32 and 0<=r["invalid_wide"]<=8192*32-r["repaired"] for r in rows)

    def distribution(loss,norm=den[:,0]):
        assert np.all(loss>=-1.e-10*norm)
        loss=np.maximum(0.,loss)
        rel=np.sqrt(loss/norm)
        j=int(np.argmax(rel))
        return dict(pooled=float(np.sqrt(loss.sum()/norm.sum())),maximum=float(rel[j]),
                    failures=int((rel>=.01).sum()),worst=rows[j]["source"])

    bad=sum(r["invalid_wide"] for r in rows)
    partial={name:distribution(m[:,:i+1,:i+1].sum((1,2))) for i,name in enumerate(AXES[:5])}
    pieces={name:distribution(m[:,i,i]) for i,name in enumerate(AXES[:5])}
    # One reference energy for the above comparisons. Reconstruct the
    # established PV-vs-EW metric with its own denominator separately.
    pv_same_contract=distribution(m[:,3,3],den[:,1])
    dot=m[:,:3,3].sum(1)
    exposed=m[:,3,3]>0.
    before=m[:,:3,:3].sum((1,2))
    after=m[:,:4,:4].sum((1,2))
    assert np.allclose(after,before+2*dot+m[:,3,3])
    # Normalize only nonzero differences. A near-zero norm has no
    # well-conditioned angle. Keep the level crossings on the full set.
    angled=exposed & (before>0)
    cos=dot[angled]/np.sqrt(before[angled]*m[angled,3,3])
    assert (np.abs(cos)<=1.+1.e-10).all()
    cross_note=dict(pairs=int(angled.sum()),same_direction_component=int((cos>0).sum()),
                    cosine_median=float(np.median(cos)) if cos.size else None,
                    cast_crosses_up=int(((after<1.e-4*den[:,0]) & (energy>=1.e-4*den[:,0])).sum()),
                    cast_crosses_down=int(((after>=1.e-4*den[:,0]) & (energy<1.e-4*den[:,0])).sum()))
    return dict(layers=len(rows),active=int(exposed.sum()),repaired=sum(r["repaired"] for r in rows),
                interaction=cross_note,
                before_cast_budget=error_budget(before,m[:,3,3],after,den[:,0]),
                fp64_check=closed,fp32_sub_check=old,
                invalid_wide=bad,partial=partial,pieces=pieces,pv_same_contract=pv_same_contract,
                wide=None if bad else distribution(m[:,5,5]),
                improved_with_pv=int(np.count_nonzero(exposed & (after<before))),
                sum_error_energy_ratio=float((after.sum()-before.sum())/den[:,0].sum()),
                cross_energy_ratio=float(2*dot.sum()/den[:,0].sum()))


def evaluate(report):
    assert set(report["domains"])==TASKS and report["basis"]==AXES
    fields={}
    combined=[]
    for name,domain in report["domains"].items():
        rows=domain["records"]
        assert [r["index"] for r in rows]==list(range(96,192))
        fields[name]=aggregate(rows)
        combined.extend(rows)
    assert len({r["source"] for r in combined})==len(combined)
    return {**fields,"all":aggregate(combined)}


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions are required")
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    result=analyze(args.root,methods=AXES,subdir="pv-softmax64",script="pv_softmax.py",evaluate_rows=evaluate)
    args.out.write_bytes((json.dumps(result,separators=(",",":"),allow_nan=False)+"\n").encode())
    group=result["summary"]["all"]
    print({k:(v["pooled"],v["maximum"],v["failures"]) for k,v in group["partial"].items()})
    print("wide",group["wide"],"repairs",group["repaired"])
