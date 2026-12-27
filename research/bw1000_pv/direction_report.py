"""Replay the head-error geometry of the two at-risk layers.

All tracks are development tracks. A cross term is signed and uses the
same physical-cache denominator as both squared lengths. Do not sum the
two lengths or substitute them for the implementation error.
"""
from pathlib import Path
from collections import defaultdict
from statistics import median
import json
import math


def summarize(paths):
    results=defaultdict(list)
    seen=set()
    for path in paths:
        trial=json.loads(path.read_bytes())
        assert trial["complete"] and trial["numerical_only"]
        assert trial["snapshot"] not in seen and trial["query_set"]["direction"]
        seen.add(trial["snapshot"])
        found=set()
        for r in trial["tests"]:
            g=r["direction"]
            k=(r["layer"],r["variant"],r["keys"])
            assert k not in found and r["keys"] in (8192,16384,24576,32768)
            found.add(k)
            assert all(len(g[n])==32 for n in ("score","pv","cross","total"))
            for h in range(32):
                a,b,c,t=[g[n][h] for n in ("score","pv","cross","total")]
                assert math.isclose(a*a+b*b+c,t*t,abs_tol=2.e-10,rel_tol=2.e-4)
                assert abs(c)<=2*a*b+1.e-8
                results[k].append(dict(source=path.parent.name,q=h,kv=h//8,score=a,pv=b,
                                       cross=c,total=t,local=r["head_pv_l2"][h]))
    assert seen
    report={}
    for key,items in sorted(results.items()):
        assert len(items)==len(seen)*32
        report[key]=dict(maximum=max(items,key=lambda x:x["total"]),
                         above=sum(x["total"]>=.01 for x in items),
                         single=max(x["local"] for x in items),
                         max_each=sorted(max(x["total"] for x in items if x["source"]==s)
                             for s in set(x["source"] for x in items)))
    return report


if __name__=="__main__":
    root=Path(__file__).parent/"next_evidence"
    paths=sorted(root.glob("b202*/replay.json"))
    for (l,v,n),r in summarize(paths).items():
        x=r["maximum"]
        print(l,v,n,x["source"],x["q"],r["above"],
              *[round(100*t,5) for t in (median(r["max_each"]),x["total"],x["score"],x["pv"],r["single"])],
              round(10000*x["cross"],6))
