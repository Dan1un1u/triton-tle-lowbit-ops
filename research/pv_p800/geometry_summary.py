"""Combine independent CPU diagnostics without publishing activations."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

COUNTS=(4,8,16,24)
DOMAINS=("base","repeat","tables")


def metrics(matrix):
    assert matrix.shape[-1]==12 and matrix.ndim==2
    s=matrix.sum(axis=0)
    def ratio(i):
        return np.sqrt(s[i]/s[0]).item()
    def violations(i):
        return int(np.count_nonzero(matrix[:,i]>=1.e-4*matrix[:,0]))
    return dict(l2=ratio(1),mass_corrected=ratio(2),best_uniform=ratio(3),
        hull_lower=ratio(10),hull_upper=ratio(11),outside_only=ratio(9),
        zero_prefix_fraction=(s[6]/s[5]).item(),loss_on_zero_prefix=(s[4]/s[1]).item(),
        violations=violations(1),uniform_over1=violations(3),hull_lower_over1=violations(10),
        hull_upper_over1=violations(11),calls=len(matrix))


def read(path):
    return json.loads(path.read_bytes())


def combine(root):
    out={}
    for tag in DOMAINS:
        simple=read(root/"geometry"/(tag+".json"))
        path=root/"hull"/(tag+".json")
        test=read(path)
        assert test["banks"]==simple["banks"]==12 and test["iterations"]>=32
        assert tuple(test["counts"])==tuple(simple["counts"])==COUNTS
        assert set(map(int,test["items"]))==set(range(96,192))
        for k,v in test["items"].items():
            assert v["rows"]==simple["items"][k]["rows"]
            assert np.allclose(np.asarray(v["stats"])[:,:10],simple["items"][k]["stats"],
                               rtol=5e-5,atol=1e-12)
        vec=np.array([test["items"][str(i)]["stats"] for i in range(96,192)])
        assert vec.shape==(96,4,12) and np.isfinite(vec).all() and np.all(vec>=0)
        assert np.all(vec[:,:,10]<=vec[:,:,11]+1.e-10)
        assert np.all(vec[:,:,11]<=vec[:,:,3]+1.e-10)
        assert np.all(vec[:,:,3]<=vec[:,:,1]+1.e-10)
        assert np.all(vec[:,:,3]<=vec[:,:,2]+1.e-10)
        assert np.all(vec[:,:,4]<=vec[:,:,1]+1.e-10)
        d=out[tag]=dict(rows=sum(x["rows"] for x in test["items"].values()),banks=test["banks"],
              iterations=test["iterations"],source=sha256(path.read_bytes()).hexdigest())
        for k,s in [("24K",slice(0,48)),("32K",slice(48,96)),("pooled",slice(None))]:
            d[k]={str(count):metrics(vec[s,i]) for i,count in enumerate(COUNTS)}
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    result=combine(a.root)
    a.out.write_bytes((json.dumps(result,allow_nan=False,indent=2)+"\n").encode())
    for tag,domain in result.items():
        for n,k in domain["pooled"].items():
            print(tag,n," ".join(f"{100*k[i]:.4f}" for i in (
                 "l2","mass_corrected","best_uniform","hull_lower","hull_upper")),k["hull_lower_over1"])
