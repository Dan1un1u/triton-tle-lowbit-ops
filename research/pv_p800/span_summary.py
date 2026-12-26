"""Report energy pooled across rows, never an average of square roots."""
import argparse
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from geometry_summary import read, DOMAINS, COUNTS


def reduce_span(x):
    assert x.ndim==2 and x.shape[1]==14
    total=x.sum(0)
    fields={"bank":1,"signed_lower":10,"with_means_lower":11,
            "exact_denom":12,"exact_mass_correction":13}
    return {"calls":len(x), **{k:{
        "relative_l2":float(np.sqrt(total[j]/total[0])),
        "over1":int(np.count_nonzero(x[:,j]>=1.e-4*x[:,0])),
        "maximum":float(np.sqrt((x[:,j]/x[:,0]).max()))}
        for k,j in fields.items()}}


def combine(root):
    result={}
    for tag in DOMAINS:
        path=root/"span"/(tag+".json")
        data=read(path)
        ref=read(root/"geometry"/(tag+".json"))
        assert data["radius"]==1.e6 and data["banks"]==ref["banks"]==12
        assert tuple(data["counts"])==tuple(ref["counts"])==COUNTS
        assert set(map(int,data["items"]))==set(range(96,192))
        rows=data["items"]
        for i,r in rows.items():
            assert ref["items"][i]["rows"]==r["rows"]
            assert np.allclose(np.array(r["stats"])[:,:10],ref["items"][i]["stats"],rtol=5.e-5,atol=1.e-12)
        x=np.array([rows[str(i)]["stats"] for i in range(96,192)])
        assert x.shape==(96,4,14) and np.isfinite(x).all() and np.all(x>=0)
        assert np.all(x[:,:,10]<=x[:,:,12]+1.e-10)
        assert np.all(x[:,:,11]<=np.minimum(x[:,:,12],x[:,:,13])+1.e-10)
        d=result[tag]=dict(rows=sum(r["rows"] for r in rows.values()),
                    limit=data["radius"],source=sha256(path.read_bytes()).hexdigest())
        for name,s in [("24K",slice(0,48)),("32K",slice(48,None)),("pooled",slice(None))]:
            d[name]={str(n):reduce_span(x[s,i,:]) for i,n in enumerate(COUNTS)}
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    result=combine(args.root)
    args.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    for name,d in result.items():
        for n,row in d["pooled"].items():
            print(name,n,*[f'{100*v["relative_l2"]:.4f}({v["over1"]})'
                            for v in row.values() if isinstance(v,dict)])
