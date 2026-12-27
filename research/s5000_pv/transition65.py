"""Diagnostic graph timing at the Prefill to Decode transition.

The first eight calls were chosen after inspecting times55. Validate on
separate crossover runs, using the same prompt sequence. Formal timing never
reads these traces. Use paired resampling over complete order cycles only.
"""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from audit import read
from steps55 import attach

HERE = Path(__file__).resolve().parent
MODES = ("candidate","previous","matched")


def analyze(paths,monitor):
    assert len(paths) in (2,3)
    headers,records = zip(*(read(p) for p in paths))
    triple = len(paths) == 3
    n = 96 if triple else 64
    modes = MODES if triple else ("candidate","frozen")
    for name,h,rows in zip(modes,headers,records,strict=True):
        assert h["gpu"] == headers[0]["gpu"] and h.get("step_audit")
        assert h["first"] == 0 and h["count"] == len(rows) == n
        assert [r["index"] for r in rows] == list(range(n))
        assert [r["input_hash"] for r in rows] == (HERE/"request_ids.txt").read_text().splitlines()[:n]
        assert all(r["mode"] == name for r in rows)
        if triple:
            assert h["crossover"] == "triple" and h["warmup"] == 6
            assert h.get("same_writer",False) == headers[0].get("same_writer",False)
            assert not h.get("budget51")
        else:
            assert h["warmup"] == 4
    positions = [tuple(x["pair_position"] for x in group) for group in zip(*records,strict=True)]
    unique = set(permutations(range(len(modes))))
    cycle = len(unique)
    assert all(set(positions[i:i+cycle]) == unique for i in range(0,n,cycle))
    telemetry = attach(monitor, paths)
    times = {(r["arm"],r["i"]):r for r in telemetry["samples"]}
    all_graphs = Counter()
    ids = ("r44","double" if headers[0].get("same_writer") else "r30","matched") if triple else ("r44","frozen")
    arrays = {}
    for role,rows,ident in zip(modes,records,ids,strict=True):
        entries = [r["worker"]["step_times"] for r in rows]
        graph = np.array([e["replay_ms"] for e in entries])
        gaps = np.array([e["gap_ms"] for e in entries])
        total = np.array([e["total_ms"] for e in entries])
        all_graphs.update(index for e in entries for index in e["graph_index"])
        assert graph.shape == (n,127) and gaps.shape == (n,126)
        assert np.isfinite(graph).all() and np.isfinite(gaps).all()
        assert np.max(np.abs(graph.sum(1)+gaps.sum(1)-total)) < .5
        arrays[ident] = dict(first8=graph[:,:8].sum(1),rest119=graph[:,8:].sum(1),
            all_graphs=graph.sum(1),gaps=gaps.sum(1),span=total,
            decode=np.array([r["decode_s"] for r in rows])*1e3,
            pre_mhz=np.array([times[(role,i)]["pre"][2] for i in range(n)]),
            decode_mhz=np.array([times[(role,i)]["decode"][2] for i in range(n)]))
    assert len(all_graphs)==1 and sum(all_graphs.values())==127*len(modes)*n
    assert n%cycle==0
    seed=6508
    draws=np.random.default_rng(seed).integers(n//cycle,size=(20000,n//cycle))
    summary={}
    for j,control in enumerate(ids[1:],start=1):
        for test in ids[:j]:
            items={}
            for k,x in arrays[test].items():
                y=arrays[control][k]
                delta=x-y
                sample=delta.reshape(-1,cycle).mean(1)[draws].mean(1)
                items[k]=dict(test=float(x.mean()),control=float(y.mean()),diff=float(delta.mean()),
                              ci=np.quantile(sample,[.025,.975]).tolist(),higher=int((x>y).sum()))
            summary[test+" vs "+control]=items
    return dict(diagnostic_only=True,board=headers[0]["gpu"],n=n,cycle=cycle,bootstrap_seed=seed,
                graph_objects=len(all_graphs),replays=sum(all_graphs.values()),ids=ids,
                selection="first 8 chosen on times55",telemetry_interval_ms=telemetry["loop"],
                thermal_count=telemetry["thermal_count"],thermal_ms=telemetry["thermal_ms"],pairs=summary)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("monitor",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    result=analyze(a.paths,a.monitor)
    a.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    for k,pair in result["pairs"].items():
        print(k,{name:round(value["diff"],4) for name,value in pair.items()})
