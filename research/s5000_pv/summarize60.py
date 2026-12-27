"""Summarize CPU precision controls on a single captured development prompt."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def scale_fit(path):
    rows=json.loads(path.read_bytes())["rows"]
    assert len(rows)==45
    result={}
    for k in rows[0]["arms"]:
        stats=result[k]={}
        for band in ("fit","future"):
            def values(key,metric):
                return np.asarray([r["arms"][key][band][metric] for r in rows])
            row={}
            for field in ("error2","mean_bias2"):
                a,b=values(k,field),values("r51",field)
                row[field+"_root_ratio"]=float(np.sqrt(a.sum()/b.sum()))
                row[field+"_wins"]=int((a<b).sum())
            row["clips"]=int(values(k,"clips").sum())
            stats[band]=row
    return result


def attention(path):
    with gzip.open(path,"rt") as f:
        rows=[json.loads(line) for line in f]
    assert len(rows)==135
    expected={(ctx,layer) for ctx in (16384,24576,32768)
              for layer in range(48) if layer not in (4,14,45)}
    assert {(r["ctx"],r["layer"]) for r in rows}==expected
    assert all((r["random_n"],r["final_n"],r["seed"])==(128,32,261227) for r in rows)
    ss={k:np.asarray([r["ss"][k] for r in rows]) for k in rows[0]["ss"]}
    assert all(np.isfinite(v).all() and np.all(v>=0) for v in ss.values())
    norm=ss.pop("norm")
    assert np.all(norm>0)
    result={}
    weights=np.array([(8192-32)/128,1.])
    for name,e in ss.items():
        bands={}
        for part,col in (("uniform_before_end",0),("final32",1),("weighted",None)):
            def select(x):
                return x[:,col] if col is not None else x@weights
            err=select(e)
            denom=select(norm)
            l2=np.sqrt(err/denom)
            baseline=select(ss["plain"])
            bands[part]=dict(combined=float(np.sqrt(err.sum()/denom.sum())),
                             p95=float(np.quantile(l2,.95)),peak=float(l2.max()),
                             over=int((l2>=.01).sum()),
                             better=int((err<baseline).sum()),
                             worse=int((err>baseline).sum()),
                             ratio=float(np.sqrt(err.sum()/baseline.sum())))
        result[name]=bands
    return result


def summarize(root):
    return dict(precision_only=True,phase=scale_fit(root/"phase59.json"),
                attention=attention(root/"phase60.jsonl.gz"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--data",type=Path,default=Path(__file__).parent/"evidence")
    a=p.parse_args()
    out=summarize(a.data)
    for k,r in out["attention"].items():
        print(k,*[round(r[z]["ratio"],6) for z in ("weighted","final32")],
              r["weighted"]["better"],r["weighted"]["over"])
    a.out.write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
