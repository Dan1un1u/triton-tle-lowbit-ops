"""Separate device activity from host/stream intervals in a single traced request.

Only derived aggregates are written. Trace durations and inter-graph gaps are
diagnostics; they never replace independent unprofiled request measurements.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from graph_spans import analyze as graphs, get_trace, DEVICE_CATEGORIES, markers
from scan_profile import active_union, correlation, annotate_launches
from profile_details import find_steps


def kind(name, scopes):
    if "bwpv::block127" in name:
        return "attention"
    if name.startswith("_rescue"):
        return "rescue"
    if name.startswith("_produce"):
        return "qkv_producer"
    if name.startswith("_pack_dwords"):
        return "stage"
    if name.startswith(("_square_panels","_paired_stream","_gate_product")):
        return "gate_up_swiglu"
    if name.startswith("_encode_product"):
        return "encode"
    if name.startswith(("_down_projection", "_ordered_down", "_linear_down")):
        return "down"
    if name.startswith("_merged_norm"):
        return "cross_norm"
    if name.startswith("_mix"):
        return "mix"
    if name.startswith("_rmsnorm"):
        return "rmsnorm"
    if name.startswith("_tile_panel_gemm"):
        return "qkv_projection"
    if name.startswith("_scaled_gemm"):
        return "other_projection"
    if name.startswith(("_encode_o_projection","_o_rows")):
        return "encode_o"
    if "moe_dispatch" in scopes or "routing" in scopes:
        return "other_experts"
    if "attention" in scopes:
        return "other_attention"
    return "other"


def expected_launches(run):
    from prefill_rules import validated, KEYS
    from risk import LOCAL_KV
    chosen=run.get("refinement")
    if not chosen:
        routes={(n,l):run["variant"] for n in KEYS for l in range(48)}
    else:
        routes=validated(chosen)
    # A partial head mask launches the disjoint base and refined heads.
    # Their union still represents exactly one operator call per layer.
    return [48+sum(0<len(LOCAL_KV.get(routes[n,l],()))<4 for l in range(48)) for n in KEYS]


def summarize(events,run):
    scopes,launches=annotate_launches(events)
    steps=find_steps(events,"PREFILL")
    assert len(steps)==4
    phases=markers(events)
    groups=[[] for _ in steps]
    phase_rows={k:[] for k in phases}
    for e in events:
        if e.get("ph")!="X" or e.get("cat") not in DEVICE_CATEGORIES or e.get("dur",0)<=0:
            continue
        ts=e["ts"]
        stop=ts+e["dur"]
        for k,(a,b) in phases.items():
            if ts<b and stop>a:
                phase_rows[k].append((max(ts,a),min(stop,b)))
        cid=correlation(e)
        host=launches.get(cid)
        if not host:
            continue
        for i,s in enumerate(steps):
            if (s["ts"]<=host["ts"]<s["ts"]+s["dur"] and
                (s["pid"],s["tid"])==(host["pid"],host["tid"])):
                groups[i].append((kind(e["name"],scopes.get(cid,())),ts,stop))
                break
    totals={}
    for k,intervals in phase_rows.items():
        a,b=phases[k]
        busy=active_union(intervals)
        totals[k]=dict(wall_ms=(b-a)/1000,busy_ms=busy/1000,uncovered_ms=(b-a-busy)/1000,
                       overlap_ms=(sum(y-x for x,y in intervals)-busy)/1000)
    chunks=[]
    for i,rows in enumerate(groups):
        sums,counts=Counter(),Counter()
        for k,t,end in rows:
            sums[k]+=(end-t)/1000
            counts[k]+=1
        busy=active_union((a,b)for k,a,b in rows)/1000
        chunks.append(dict(keys=(i+1)*8192,calls=dict(counts),ms=dict(sums),busy_ms=busy,
                           overlap_ms=sum(sums.values())-busy))
    g=graphs(events)
    data=dict(phases=totals,chunks=chunks,graph=g["summary"],expected=expected_launches(run),nodes=g["nodes"],
              layout=g["layout"],replays=len(g["per_graph"]))
    verify(data)
    return data


def verify(result):
    assert result["replays"]==127 and result["nodes"]>0
    assert [x["keys"] for x in result["chunks"]]==[8192,16384,24576,32768]
    for step,n in zip(result["chunks"],result["expected"],strict=True):
        assert all(t>=0 and math.isfinite(t) for t in step["ms"].values())
        assert step["overlap_ms"]>=-1.e-3
        for k in ("attention","qkv_producer","rescue","stage","gate_up_swiglu","mix","down","encode"):
            assert 48<=n<=96
            count = n if k=="attention" else 48
            if k == "mix" and step["calls"].get("cross_norm",0):
                assert step["calls"]["cross_norm"] == 47 and step["calls"]["rmsnorm"] == 50
                count=1
            if step["calls"].get(k)!=count:
                raise ValueError((k,step["keys"],step["calls"].get(k)))
        assert set(step["calls"])==set(step["ms"])
        assert abs(sum(step["ms"].values())-step["overlap_ms"]-step["busy_ms"])<.001
    for t in result["phases"].values():
        assert t["busy_ms"]>0 and t["overlap_ms"]>-.001 and t["uncovered_ms"]>=0
        assert abs(t["wall_ms"]-t["busy_ms"]-t["uncovered_ms"])<.001
    assert result["graph"]["device_union_ms"] <= result["phases"]["decode"]["busy_ms"]+.001


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    profile=json.loads((args.trace.parent/"profiled.json").read_bytes())
    record=json.loads((args.trace.parent/"requests.json").read_bytes())
    assert record["complete"] and record["median"]==profile["median"] and record["binary"]==profile["binary"]
    audit=profile["profiled"]["audit"]
    pv=audit["pv"]
    assert audit["graph_replays"]==127 and pv["calls"]==192
    assert pv["variant"]==record["variant"] and pv.get("refinement")==record.get("refinement")
    out=summarize(get_trace(args.trace),pv)
    with args.output.open("x") as f:
        json.dump(out,f,allow_nan=False,indent=2)
        f.write("\n")
    print(out["phases"])
    print({k:round(sum(c["ms"].get(k,0) for c in out["chunks"]),3)
           for k in sorted(set().union(*(c["ms"] for c in out["chunks"])))})
