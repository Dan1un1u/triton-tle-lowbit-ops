"""Re-evaluate key redistribution and verify the baseline independently."""
import argparse
from pathlib import Path
from hashlib import sha256
import json
import math
import numpy as np

from geometry_summary import COUNTS,DOMAINS,read


def collect(root):
    result={}
    for name in DOMAINS:
        path=root/"keyprior"/(name+".json")
        q=read(path)
        ref=read(root/"geometry"/(name+".json"))
        assert q["banks"]==ref["banks"]==12 and tuple(q["counts"])==COUNTS
        assert set(q["rows"])==set(ref["items"])==set(map(str,range(96,192)))
        record=result[name]=dict(source=sha256(path.read_bytes()).hexdigest(),points={})
        records=[q["rows"][str(j)] for j in range(96,192)]
        e=np.array([r["energy"] for r in records])
        for i,r in enumerate(records):
            cmp=ref["items"][str(i+96)]
            assert r["rows"]==cmp["rows"]
            x=np.array(cmp["stats"])
            assert np.allclose(e[i],x[:,0],rtol=2.e-4,atol=1.e-8)
            # Prefix-difference arithmetic vs summing in FP64 separately.
            assert np.allclose(r["loss"]["normal"],x[:,1],rtol=5.e-4,atol=4.e-9)
        for k in records[0]["loss"]:
            loss=np.array([r["loss"][k] for r in records])
            assert loss.shape==(96,4) and np.all(np.isfinite(loss)) and loss.min()>=0.
            detail=record["points"][k]={}
            for j,n in enumerate(COUNTS):
                rel=np.sqrt(loss[:,j]/e)
                detail[n]=dict(energy_l2=math.sqrt(loss[:,j].sum()/e.sum()),
                   over1=int((rel>=.01).sum()),worst=float(rel.max()),
                   over1_24k=int((rel[:48]>=.01).sum()),over1_32k=int((rel[48:]>=.01).sum()))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    out=collect(a.root)
    a.out.write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    for method in out["base"]["points"]:
        print(method,*(f'{out[name]["points"][method][j]["energy_l2"]:.3%}' for name in DOMAINS for j in (8,24)))
