"""Report distribution tails in physical-cache, full-output reference checks.

Use raw relative errors in JSON. A head observation is one layer, chunk and
Q head on one prompt, not an independent statistical replicate. Threshold
counts across heads do not estimate confidence intervals for task scores.
"""
from collections import Counter
import argparse
import json
import math
from pathlib import Path


def tails(samples, limit=.01):
    ranked = sorted(samples, key=lambda r: r["l2"])
    assert ranked and all(math.isfinite(r["l2"]) and r["l2"]>=0 for r in ranked)
    def value(q):
        return ranked[math.ceil(q*len(ranked))-1]["l2"]
    bad = [x for x in ranked if x["l2"]>=limit]
    return dict(count=len(ranked), p50=value(.5), p95=value(.95), p99=value(.99),
                max=ranked[-1], at_or_above_1pct=len(bad),
                affected_layers=sorted({x["layer"] for x in bad}), worst=ranked[-5:][::-1])


def describe(data):
    assert data["verified"] and data["complete"]
    rows=data["tests"]
    assert len(rows)==4*len(data["layers"])
    assert {(t["layer"],t["keys"]) for t in rows} == {
        (l,n) for n in (8192,16384,24576,32768) for l in data["layers"]}
    queries=sum(t["elements"] for t in rows)
    assert queries==len(rows)*8192*32*128
    result=dict(elements=queries, case=data["case"], input_digest=data["prompt_digest"],
                variant_histogram=dict(Counter(str(t["variant"]) for t in rows)),
                rescues=sum(t["flags"] for t in rows), possible=8192*len(rows))
    def label(t):
        return dict(layer=t["layer"],keys=t["keys"],variant=t["variant"])
    for k in ("same_l2","pv_only_l2","scale_l2","exponent_l2","algorithm_l2","actual_l2"):
        result[k]=tails([dict(**label(t), l2=t[k]) for t in rows])
    for k in ("head_same_l2","head_pv_l2","head_actual_l2"):
        assert all(len(t[k])==32 for t in rows)
        result[k]=tails([dict(**label(t),q=h,kv=h//8,l2=x)
                         for t in rows for h,x in enumerate(t[k])])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checked", nargs="+", type=Path, help="livecheck.json or checked.json")
    for path in p.parse_args().checked:
        result=describe(json.loads(path.read_bytes()))
        print(path.parent.name, json.dumps(result, ensure_ascii=True))


if __name__=="__main__":
    main()
