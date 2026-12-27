"""Recompute the short paired diagnostic and check replay/PMU identity."""
import gzip
import json
from pathlib import Path
from collections import Counter
import numpy as np
from audit import read

D=Path(__file__).resolve().parent/"evidence"


def paired():
    base,fp=(read(D/(name+".jsonl.gz")) for name in ("trace31","trace31-fp16"))
    assert base[0]["gpu"]==fp[0]["gpu"]
    assert len(base[1])==len(fp[1])==12
    tag=base[1][0]["input_hash"]
    for i,(a,b) in enumerate(zip(base[1],fp[1])):
        assert a["mode"]=="candidate" and b["mode"]=="matched"
        assert (a["pair_position"],b["pair_position"])==(i%2,1-i%2)
        assert a["input_hash"]==b["input_hash"]==tag
        assert a["worker"]["pv"]["protected"]==[4,14,45]
    ii=np.random.default_rng(261227).integers(0,12,(20000,12))
    for k in ("prefill_s","decode_s","wall_s"):
        ms=np.array([[1000*x[k] for x in arm[1]] for arm in (base,fp)])
        savings=ms[1]-ms[0]
        print(k,ms.mean(axis=1),savings.mean(),np.quantile(savings[ii].mean(1),[.025,.975]),int((savings>0).sum()))
    for n in ("trace31fp8","trace31fp16"):
        sums=Counter()
        for c in json.loads((D/(n+".json")).read_bytes())["per_chunk"].values():
            for k,v in c.items():
                sums[k.split("_")[0]]+=v["total_ms"]
        print(n,sums)
    libs=json.loads((D/"pairkern31.json").read_bytes())["cases"][0]["libraries"]
    for n in ("pm31","pmt31"):
        report=json.loads((D/(n+".json")).read_bytes())
        assert report["identities"]==libs and report["case"]==[47,8192,32768]
    dispatch=base[1][0]["worker"]["pv"]
    assert libs["fp8"]["hashes"]==dispatch["hashes"] and libs["fp16"]["hashes"]==dispatch["fp_hashes"]


def factorial():
    for name in ("sens31","sens131","typ31"):
        with gzip.open(D/(name+".jsonl.gz"),"rt") as f:
            rows=list(map(json.loads,f))
        assert len(rows)==12 and len({(r["layer"],r["ctx"]) for r in rows})==12
        for r in rows:
            assert r["n"]==256 and len(r["heads"])==32
            norm=sum(x["ref"] for x in r["heads"])
            for k,v in r["l2"].items():
                assert abs((sum(x[k] for x in r["heads"])/norm)**.5-v)<1.e-8
            if r['layer'] in (4,14,45):
                print(name,r["ctx"],r["layer"],[round(100*r["l2"][k],4) for k in ("B","C","D","interaction","renorm")])


if __name__=="__main__":
    paired()
    factorial()
