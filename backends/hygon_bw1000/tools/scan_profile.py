"""Summarize a BW1000 Kineto trace for module and graph-node attribution."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from bisect import bisect_right
import gzip
import json
from pathlib import Path

DEVICE_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}


def get_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)["traceEvents"]


def correlation(event):
    return event.get("args", {}).get("correlation")


def markers(events):
    names = ("BW_PHASE_PREFILL_BEGIN", "BW_PHASE_DECODE_BEGIN", "BW_PHASE_REQUEST_END")
    found = {}
    for event in events:
        if event.get("ph") == "X" and event.get("cat") == "user_annotation" and event.get("name") in names:
            found[event["name"]] = event["ts"]
    if set(found) != set(names):
        raise RuntimeError(f"Missing phase cross-check: {found}")
    return dict(prefill=(found[names[0]], found[names[1]]), decode=(found[names[1]], found[names[2]]))


def annotate_launches(events):
    annotations = defaultdict(list)
    runtime = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        cat = event.get("cat")
        name = event.get("name", "")
        thread = (event.get("pid"), event.get("tid"))
        if cat == "user_annotation" and name.startswith("BW_MODULE::"):
            annotations[thread].append((event["ts"], event["ts"] + event["dur"], name[11:]))
        elif cat in ("cuda_runtime", "hip_runtime", "cuda_driver") and correlation(event) is not None:
            runtime[thread].append(event)
    spans = {}
    launches = {}
    for thread, thread_events in runtime.items():
        scopes = sorted(annotations[thread])
        start = 0
        active = []
        for event in sorted(thread_events, key=lambda row: row["ts"]):
            ts = event["ts"]
            active = [scope for scope in active if scope[1] > ts]
            while start < len(scopes) and scopes[start][0] <= ts:
                if scopes[start][1] > ts:
                    active.append(scopes[start])
                start += 1
            cid = correlation(event)
            if active:
                spans[cid] = tuple(v[2] for v in sorted(active, key=lambda v: (v[0],-v[1])))
            launches[cid] = event
    return spans, launches


def active_union(intervals):
    total = 0.0
    end = float("-inf")
    for start, stop in sorted(intervals):
        if start >= end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = max(end, stop)
    return total


def scan(path):
    events = get_trace(path)
    stages = markers(events)
    spans, launches = annotate_launches(events)
    devices = sorted((event for event in events if event.get("cat") in DEVICE_CATEGORIES
                      and event.get("ph") == "X" and event.get("dur",0) > 0), key=lambda e:e["ts"])
    report = {"source": path.name, "event_categories": dict(Counter(e.get("cat","none") for e in events))}
    buckets = {}
    sigs = {}
    for name,(start,stop) in stages.items():
        scope_counts = defaultdict(lambda: [0.0,0])
        hist = defaultdict(lambda: [0.0,0])
        graph_nodes = Counter()
        intervals = []
        device_sum = 0.0
        for event in devices:
            ts=event["ts"]
            if ts < start or ts >= stop:
                continue
            cid=correlation(event)
            launch=launches.get(cid,{})
            if launch.get("name") in ("hipGraphLaunch", "cudaGraphLaunch"):
                graph_nodes[cid]+=1
            key=(event["name"], spans.get(cid,()),event["cat"])
            duration=event["dur"]
            hist[key][0]+=duration
            hist[key][1]+=1
            scope=spans.get(cid,())
            scope_name="/".join(scope)
            scope_counts[scope_name][0]+=duration
            scope_counts[scope_name][1]+=1
            intervals.append((ts,ts+duration))
            device_sum+=duration
        num_graphs = sum(launch["name"] in ("hipGraphLaunch","cudaGraphLaunch") and start <= launch["ts"] < stop
                         for launch in launches.values())
        counts = Counter(graph_nodes.values())
        scope_ms = {group:dict(ms=ms/1000,n=n) for group,(ms,n) in scope_counts.items()}
        rows=[dict(name=k[0],scopes=k[1],cat=k[2],ms=v[0]/1000,n=v[1])
              for k,v in sorted(hist.items(),key=lambda x:-x[1][0])]
        buckets[name]=rows
        sigs[name]=dict(phase_trace_ms=(stop-start)/1000,device_sum_ms=device_sum/1000,
                        device_union_ms=active_union(intervals)/1000,
                        graph_launches=num_graphs,device_graph_replays=len(graph_nodes),
                        graph_nodes_distribution=dict(counts), kernel_signatures=len(rows),
                        annotation_scopes=scope_ms)
    report["phase_stats"]=sigs
    report["signatures"]=buckets
    return report


def main():
    p=ArgumentParser()
    p.add_argument("trace",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    result=scan(args.trace)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "signatures"}),flush=True)


if __name__=="__main__":
    main()