"""Explain changes in all-eight retrieval EM without changing the scorer."""
import argparse
import json
from pathlib import Path

import numpy as np

from stats import interval


def matrix(rows):
    y=np.asarray([r["ordered"] for r in rows])
    z=np.asarray([r["found"] for r in rows])
    n=np.asarray([r["outputs"] for r in rows])
    pos=np.asarray([r["response_order"] for r in rows])
    assert np.all((y==1)|(y==0)) and np.all(z>=y)
    assert np.all(np.sort(pos,axis=1)==np.arange(8))
    ordered=np.take_along_axis(y,np.argsort(pos,axis=1),axis=1)
    em=np.asarray([r["em"] for r in rows])
    assert np.array_equal(em,((n==8)&(y.sum(1)==8)).astype(int))
    return em,n,y,z,ordered


def summary(rows):
    em,n,y,z,rank=matrix(rows)
    return dict(n=len(rows),em=int(em.sum()),fields=int(y.sum()),retrieved_anywhere=int(z.sum()),
                emitted_eight=int((n==8).sum()),zero_parsed=int((n==0).sum()),
                all_found_nonexact=int(((em==0)&(z.sum(1)==8)).sum()),
                by_correct_count=np.bincount(y.sum(1),minlength=9).tolist(),
                by_4k_input_window=y.sum(0).tolist(),by_output_position=rank.sum(0).tolist())


def interval_cluster(v):
    """Resample questions; eight fields from one prompt stay together."""
    w,c=np.unique(v,return_counts=True)
    rep=np.random.default_rng(20261229).multinomial(len(v),c/len(v),size=20000)
    return dict(change=float(v.mean()),ci=interval(rep@w/len(v)))


def compare(x,y):
    idx=sorted(x.keys()&y.keys())
    assert idx and all((x[i]["page"],x[i]["response_order"])==(y[i]["page"],y[i]["response_order"]) for i in idx)
    a,b=(matrix([t[i] for i in idx]) for t in (x,y))
    def changed(good,bad):
        hit=(good[0]==1)&(bad[0]==0)
        return dict(n=int(hit.sum()),count_eight=int((bad[1][hit]==8).sum()),
                    still_found_all=int((bad[3][hit].sum(1)==8).sum()),
                    wrong_fields=np.bincount(8-bad[2][hit].sum(1),minlength=9).tolist())
    same=(a[0]==b[0])
    d=b[2]-a[2]
    return dict(n=len(idx),lost=changed(a,b),gained=changed(b,a),
                stable_em_net_fields=int(d[same].sum()),flip_em_net_fields=int(d[~same].sum()),
                input_window_net=d.sum(0).tolist(),output_position_net=(b[4]-a[4]).sum(0).tolist(),
                delta_em=interval_cluster(b[0]-a[0]),delta_fields=interval_cluster(d.mean(1)),
                delta_found=interval_cluster((b[3]-a[3]).mean(1)))


def report(data):
    modes={arm:{x["case"]:x for x in rows} for arm,rows in data.items()}
    assert all(len(rows)==len(modes[arm]) for arm,rows in data.items())
    order=("AB","Ah","hH","Kk","kB","FT","Fr","AX","XB","AY","YB","AH","AO","HX","OX","YJ","YK","JB","KB","BC",
           "BN","NM","MC","CP","PV","VQ","QD","DE","QE","BE","BF","AF","EF","FR",
           "HJ","OK","PG","GQ","PI","PL","VS","VW","SQ","WQ","IG","LG","IS","LW",
           "FU","EZ","ZU","BU","BZ","AU","AZ","Nn","Bn","Nm","mC")
    return dict(primary={arm:summary(rows) for arm,rows in data.items()},
                steps={a+b:compare(modes[a],modes[b]) for a,b in order if {a,b}<=set(data)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    obj=report(json.loads(args.source.read_bytes()))
    args.dest.write_bytes((json.dumps(obj,indent=2,allow_nan=False)+"\n").encode())
    for arm,d in obj["primary"].items():
        print(arm,d["n"],d["em"],d["fields"],d["all_found_nonexact"])
