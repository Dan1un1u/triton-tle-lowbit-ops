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


def tile_work(rows):
    """Count CTA x 128-key groups, not nonzero scores or hardware time.

    In these releases four waves own 16 queries at a time per KV head.
    The suffix and warm prefix share the same 128-key ownership as the
    integer interior. Separate emergency flags can bypass or repeat work.
    Counts describe the planned schedule before such retries.
    """
    from risk import FRONT
    rows=list(rows)
    counts=Counter(interior=0, raw=0, edge=0, extra=0)
    heads = shifted = 0
    for item in rows:
        n = item["keys"]
        assert n in (8192,16384,24576,32768)
        assert len(item["shift"])==4 and FRONT[item["variant"]]==2048
        for start in item["shift"]:
            assert start==65536 or n-8192<=start<n-256 and start%32==0
            heads += 1
            shifted += int(start!=65536)
            for block in range(64):
                # Eight 16-query CTAs end in the same causal 128-key group.
                end = (n-8192)//128+block+1
                if n==8192 and block<16:
                    counts["raw"] += 8*end
                    continue
                stop = end-2
                active = min(stop, int(start)//128)
                assert active>=2
                counts["interior"] += 8*(active-2)
                counts["edge"] += 8*4
                counts["extra"] += 8*(stop-active)
    total=sum(counts.values())
    assert total==sum(4*8*(64*((t["keys"]-8192)//128)+64*65//2) for t in rows)
    return dict(**counts, total=total, shifted=shifted, heads=heads)


def work_bounds(shifted, width_sum, max_width=62):
    """Bounds for the contiguous 256-edge policy, shifts in 128-key units.

    A head triggering k groups early adds 8*(1+...+k) CTA key groups
    across all query positions. For the stored sum of widths, convexity
    minimizes this work at equal widths, and maximizes it at the bounds.
    This says nothing about the cost of an individual group.
    """
    if shifted==0:
        assert width_sum==0
        return 0,0
    assert max_width>1 and 1<=shifted<=768 and shifted<=width_sum<=shifted*max_width
    def f(k):
        return 4*k*(k+1)
    a,r=divmod(width_sum,shifted)
    least=(shifted-r)*f(a)+r*f(a+1)
    b,s=divmod(width_sum-shifted,max_width-1)
    most=b*f(max_width)+(shifted-b)*f(1)+(f(1+s)-f(1))
    return least,most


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
    result["tiles"] = tile_work(rows)
    result["tiles_by_chunk"] = {str(n):tile_work(t for t in rows if t["keys"]==n)
                                for n in (8192,16384,24576,32768)}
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
