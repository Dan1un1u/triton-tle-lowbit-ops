"""Extract capture-node order and Prefill Attention times from a complete request."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

from scan_profile import DEVICE_CATEGORIES, annotate_launches, correlation, get_trace, markers


def find_steps(events, phase):
    name = f"BW_STEP::{phase}"
    return sorted((e for e in events if e.get("name") == name and e.get("cat") == "user_annotation"
                   and e.get("ph") == "X"), key=lambda e: e["ts"])


def details(path):
    events = get_trace(path)
    phases = markers(events)
    spans, launches = annotate_launches(events)
    steps = find_steps(events,"PREFILL")
    assert len(steps) == 4, len(steps)
    graph = defaultdict(list)
    chunk = [defaultdict(lambda: [0.0,0]) for _ in steps]
    for event in events:
        cat = event.get("cat")
        if cat not in DEVICE_CATEGORIES or event.get("ph") != "X" or event.get("dur",0) <= 0:
            continue
        cid = correlation(event)
        launch = launches.get(cid)
        if launch is None:
            continue
        ts = launch["ts"]
        if launch["name"] in ("hipGraphLaunch","cudaGraphLaunch") and phases["decode"][0] <= ts < phases["decode"][1]:
            graph[cid].append(event)
        else:
            for i, step in enumerate(steps):
                if step["pid"] == launch["pid"] and step["tid"] == launch["tid"] and step["ts"] <= ts < step["ts"] + step["dur"]:
                    record = chunk[i][(event["name"],spans.get(cid,()),cat)]
                    record[0] += event["dur"] / 1000
                    record[1] += 1
                    break

    graphs = [sorted(g, key=lambda event:event["ts"]) for cid,g in sorted(graph.items(),key=lambda item:launches[item[0]]["ts"])]
    assert len(graphs) == 127, len(graphs)
    layout = tuple(e["name"] for e in graphs[0])
    same_layout_count = sum(tuple(e["name"] for e in g) == layout for g in graphs)
    each_graph = []
    if same_layout_count == len(graphs):
        for index, kernels in enumerate(zip(*graphs)):
            each_graph.append(dict(index=index,name=layout[index],cat=kernels[0]["cat"],
                                   ms=sum(e["dur"] for e in kernels)/1000, count=len(kernels)))
    phase_chunks = []
    for step, data in zip(steps,chunk):
        views = [dict(name=k[0],scopes=k[1],cat=k[2],ms=v[0],n=v[1])
                 for k,v in sorted(data.items(), key=lambda x: -x[1][0])]
        phase_chunks.append(dict(step_cpu_ms=step["dur"]/1000,
                                 gpu_ms=sum(v["ms"] for v in views), signatures=views))
    return dict(phase=phases,graph_count=len(graphs),same_layout_replays=same_layout_count,
                nodes_in_each_graph=dict(Counter(len(g) for g in graphs)),graph=each_graph,
                prefill_chunks=phase_chunks)


if __name__ == "__main__":
    p=ArgumentParser()
    p.add_argument("trace",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    result=details(args.trace)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(args.trace, "prefill chunks", [(x["gpu_ms"],len(x["signatures"])) for x in result["prefill_chunks"]],
          "graphs", result["nodes_in_each_graph"], "same_layout", result["same_layout_replays"])