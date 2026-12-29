"""Summaries of single-board interleaved trials. No fitted cross-session baselines."""
import argparse
import json
from pathlib import Path
import random
import statistics as st


TIMES=("prefill_s","decode_s","wall_s")


def by_order(delta,repeats=20000):
    """Sample a block of two consecutive pairs (AB then BA) as the unit."""
    assert len(delta)>=4 and len(delta)%2==0
    pairs=[(x+y)/2 for x,y in zip(delta[::2],delta[1::2])]
    rng=random.Random(296)
    boot=sorted(sum(rng.choices(pairs,k=len(pairs)))/len(pairs) for _ in range(repeats))
    return dict(saved_ms=st.fmean(delta),ci95_block_ms=[boot[repeats//40],boot[-repeats//40-1]],
                by_order_ms=[st.fmean(delta[::2]),st.fmean(delta[1::2])],
                positive_blocks=sum(v>0 for v in pairs),n_blocks=len(pairs))


def ablation(raw):
    """Fixed trajectories only. Compare two candidates using the same graph."""
    assert raw["graph_replays"]==127 and not raw["natural"] and len(raw["comparisons"])==2
    a,b=raw["comparisons"]
    assert a.endswith("+cross") and b.endswith("+cross")
    d=dict(control=a,candidate=b,unit="ms",n=raw["n"])
    for t in TIMES:
        q0,q1=[raw["comparisons"][k][t]["pairs_ms"] for k in (a,b)]
        # (S296-b) - (S296-a) is a - b in the very same triplet.
        dt=[v-u for u,v in zip(q0,q1,strict=True)]
        assert len(dt)==d["n"]
        w=d[t[:-2]]=by_order(dt)
        for arm in (a,b):
            w[arm]=raw["summary"][arm]["mean"][t]*1e3
        assert abs(w[a]-w[b]-w["saved_ms"])<1.e-6
    return d


def summarize(raw):
    assert raw["graph_replays"]==127 and len(raw["comparisons"])==1
    key,=raw["comparisons"]
    m=raw["comparisons"][key]
    d=dict(candidate=key,unit="ms",n=raw["n"],natural=raw["natural"],
           identical_sequences=m["identical_sequences"])
    for t in TIMES:
        saved=m[t]["pairs_ms"]
        assert len(saved)==d["n"]
        term=d[t[:-2]]=by_order(saved)
        for arm in ("s296",key):
            v=raw["summary"][arm]
            term[arm]=v["mean"][t]*1e3
        assert abs(term["s296"]-term[key]-term["saved_ms"])<1e-6
        term["ratio"]=term["s296"]/term[key]
    return d


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,nargs="+")
    for path in p.parse_args().input:
        d=summarize(json.loads(path.read_bytes()))
        v=d["candidate"]
        print(path.stem,d["n"],v,d["identical_sequences"],"same tokens",d["unit"])
        for name in ("prefill","decode","wall"):
            a=d[name]
            print(name,*(round(a[t],3) for t in ("s296",v,"saved_ms")),
                  [round(n,3) for n in a["ci95_block_ms"]],a["positive_blocks"],"/",a["n_blocks"])
