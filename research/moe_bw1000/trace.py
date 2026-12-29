"""Split the qualified S296 trace by actual launch positions, outside timed requests."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bw1000_pv"))
from graph_spans import analyze,get_trace,DEVICE_CATEGORIES,annotate_launches,correlation,markers,union
from profile_details import find_steps
import activity_report


def extract(folder):
    receipt=json.loads((folder/"requests.json").read_bytes())
    assert receipt["complete"] and not receipt["natural"]
    assert receipt["dataflow"]=="1153/256/pack4_kn"
    rows=receipt["samples"]
    a=rows[0]["audit"]
    assert a["producer"]["method"]=="dpp16" and a["decode_mv"]["modes"]=={"gate":87}
    assert a["decode_pages"]["choice"]=="flip8"
    assert all(not a[k]["shadow"] for k in ("norm_router","wave_tail","hidden_qkv"))
    assert all(x["audit"]["graph_replays"]==127 and x["audit"]["pv"]["calls"]==192 for x in rows)
    events=get_trace(folder/"solo.trace.json")
    graphs=analyze(events)
    activity=activity_report.summarize(events,receipt)
    sc,hosts=annotate_launches(events)
    steps=find_steps(events,"PREFILL")
    blocks=[[] for _ in range(4)]
    assert len(steps)==4
    for e in events:
        if e.get("ph")!="X" or e.get("cat") not in DEVICE_CATEGORIES or e.get("dur",0)<=0: continue
        h=hosts.get(correlation(e))
        if not h: continue
        for i,s in enumerate(steps):
            if (s["ts"]<=h["ts"]<s["ts"]+s["dur"] and (h["pid"],h["tid"])==(s["pid"],s["tid"])):
                blocks[i].append(e)
                break
    stages=collections.defaultdict(list)
    block_times=[]
    for i,rows0 in enumerate(blocks):
        chunk=collections.defaultdict(float)
        block=sorted(rows0,key=lambda x:x["ts"])
        gates=[j for j,x in enumerate(block) if x["name"].startswith("_square_panels")]
        assert len(gates)==48
        for j in gates:
            # ID offsets are only used after checking the sequence and scopes.
            ns={k:block[j+k]["name"] for k in range(-19,7)}
            assert ns[-19].startswith("_rmsnorm") and "routing" in sc[correlation(block[j-18])]
            assert "topkGatingSoftmax" in ns[-17]
            assert "radix_sort" in ns[-14] and all("merge" in ns[k] for k in range(-13,-7))
            assert "searchsorted" in ns[-5] and "_invert_routes" in ns[-3]
            assert all(ns[k].startswith("_expert_ends") for k in (-2,2))
            assert all(ns[k].startswith("_tile_experts") for k in (-1,3))
            assert ns[1].startswith("_encode_product") and ns[4].startswith("_down_projection")
            assert ns[5].startswith("_mix") and ns[6].startswith("_rmsnorm")
            parts=dict(post_attention_norm=[-19],router=[-18],topk=[-17],order=list(range(-16,-7)),
                       counts=list(range(-7,-3)),inverse=[-3],tile_maps=[-2,-1,2,3],
                       gate_swiglu=[0],encode=[1],down=[4],mix=[5],next_norm=[6])
            for key,idx in parts.items():
                val=sum(block[j+t]["dur"] for t in idx)
                stages[key].append(val)
                chunk[key]+=val/1000
            for name,start in (("moe",-18),("including_norm",-19),("experts",-3)):
                rows1=block[j+start:j+6]
                left,right,holes=union(rows1)
                stages[name+"_span"].append(right-left)
                stages[name+"_union"].append(right-left-holes)
                stages[name+"_holes"].append(holes)
                chunk[name+"_union"]+=(right-left-holes)/1000
        block_times.append(chunk)
    stats={k:dict(ms=sum(v)/1000,median_us=st.median(v),min_us=min(v),max_us=max(v),
                  p95_us=sorted(v)[int(len(v)*.95)]) for k,v in stages.items()}
    d={}
    for tag,needle in (("router_norm","_route_norm"),("topk_gate","rank_wave_mv"),("tail","tail_wave_mv"),
                       ("adjacent_hidden","_hidden_linear")):
        k,=[x for x in graphs["kernels"] if needle in x["symbol"]]
        assert k["count"]==(47 if tag=="adjacent_hidden" else 48)
        d[tag]=dict(ms=k["ms"],us_per_call=k["ms"]*1000/(k["count"]*127),calls=k["count"]*127)
    return dict(activity=activity["phases"],prefill=stats,blocks=block_times,decode=d,
                graph=graphs["summary"],nodes=graphs["nodes"],layout=graphs["layout"],
                attention=receipt["binary"],refinement=receipt["refinement"]["sha256"],
                gate=a["expert_next"]["code"]["pack4_kn"],median=receipt["median"],
                trace_sha=hashlib.sha256((folder/"solo.trace.json").read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    r=extract(a.folder)
    assert not a.output.exists()
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    for name in ("prefill","decode"):
        print(name,{k:round(v["ms"],3) for k,v in r[name].items()})
    print("unprofiled",r["median"])
