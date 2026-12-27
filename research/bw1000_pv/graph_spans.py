"""Measure union, holes and sequence per graph in a separate annotated replay.

Do not sum independent engines, or compare these annotated wall durations to
untraced generation. Correlation IDs and absolute timestamps stay on device.
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backends/hygon_bw1000/tools"))
from scan_profile import DEVICE_CATEGORIES, annotate_launches, correlation, get_trace, markers


def union(events):
    spans = sorted((v["ts"],v["ts"]+v["dur"]) for v in events)
    left, last = spans[0]
    holes = 0.
    for a,b in spans[1:]:
        holes += max(0.,a-last)
        last = max(last,b)
    return left,last,holes


def analyze(events):
    phases = markers(events)
    _, launches = annotate_launches(events)
    lo, hi = phases["decode"]
    groups = defaultdict(list)
    for event in events:
        if (event.get("cat") not in DEVICE_CATEGORIES or event.get("ph")!="X"
                or event.get("dur",0)<=0):
            continue
        ident = correlation(event)
        parent = launches.get(ident)
        if not parent or parent["name"] not in ("hipGraphLaunch","cudaGraphLaunch"):
            continue
        if lo <= parent["ts"] < hi:
            groups[ident].append(event)
    assert len(groups)==127
    spans, nodes, launches_order = [], [], []
    signature, totals, counts = None, Counter(), Counter()
    last = None
    for i,k in enumerate(sorted(groups,key=lambda j:launches[j]["ts"])):
        events = sorted(groups[k],key=lambda e:e["ts"])
        first,end,gap = union(events)
        names = [x["name"] for x in events]
        if i==0:
            counts.update(names)
            signature = hashlib.sha256(json.dumps(names).encode()).hexdigest()
        assert hashlib.sha256(json.dumps(names).encode()).hexdigest()==signature
        for v in events:
            totals[v["name"]] += v["dur"]
        host = launches[k]
        launches_order.append(host["ts"])
        nodes.append(len(events))
        spans.append(dict(index=i,inside_us=end-first,empty_inside_us=gap,
                          inter_graph_us=(first-last if last is not None else None),
                          host_duration_us=host["dur"]))
        last=end
    assert len(set(nodes))==1 and min(t["inter_graph_us"] for t in spans[1:]) >= 0
    data = {}
    for key in ("inside_us","empty_inside_us","inter_graph_us","host_duration_us"):
        data[key[:-2]+"ms"]=sum(x[key] or 0. for x in spans)/1000.
    data["device_union_ms"]=data["inside_ms"]-data["empty_inside_ms"]
    data["all_spans_ms"]=data["inside_ms"]+data["inter_graph_ms"]
    data["annotated_phase_ms"]=(hi-lo)/1000.
    data["host_interlaunch_ms"]=(launches_order[-1]-launches_order[0])/1000.
    return dict(per_graph=spans, summary=data, nodes=nodes[0], layout=signature,
                kernels=[dict(symbol=k[:96],symbol_sha256=hashlib.sha256(k.encode()).hexdigest(),
                              count=counts[k],ms=v/1000.) for k,v in totals.most_common()])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = analyze(get_trace(args.trace))
    with args.output.open("x") as f:
        print(json.dumps(result,indent=2,allow_nan=False),file=f)
    print(result["nodes"],{k:round(v,2) for k,v in result["summary"].items()})
