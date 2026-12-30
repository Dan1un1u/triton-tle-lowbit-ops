"""Attribute additional untimed HCU replays by TopK position and HIP graph correlation."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bw1000_pv"))
from graph_spans import get_trace,DEVICE_CATEGORIES,annotate_launches,correlation,union
from tally import split,read,sha


def visits(raw):
    events=get_trace(raw)
    _,launch=annotate_launches(events)
    gpu=sorted([v for v in events if v.get("ph")=="X" and
                v.get("cat") in DEVICE_CATEGORIES and v.get("dur",0)>0],key=lambda e:e["ts"])
    graphs=collections.defaultdict(list)
    for e in gpu:
        cid=correlation(e)
        host=launch.get(cid)
        if host and host["name"] in ("hipGraphLaunch","cudaGraphLaunch"):
            graphs[cid].append(e)
    assert len(graphs)==127,len(graphs)
    return gpu,list(graphs.values())


def envelope(gpu):
    start,stop,gaps=union(gpu)
    return dict(span=stop-start,union=stop-start-gaps,idle=gaps)


def describe(values):
    s=sorted(values)
    return dict(count=len(values),sum_ms=sum(values)/1000,median_us=st.median(values),
                min_us=s[0],p95_us=s[int(.95*len(s))],max_us=s[-1])


def decode(graphs,opts="",*,device_choice=False):
    nodes=collections.defaultdict(list)
    times=collections.defaultdict(list)
    last=signature=common=None
    router="_route_norm_m28" if "r" in opts else "_route_norm"
    head="selected_mv" if "g" in opts else "rank_wave_mv"
    tail="tail16" if "t" in opts else "tail_wave_mv"
    if device_choice:
        assert opts=="rgt"
        head,tail="controlled_gate","controlled_tail"
    for g in graphs:
        mark=hashlib.sha256(json.dumps([v["name"] for v in g]).encode()).hexdigest()
        if signature is None: signature=mark
        assert signature==mark
        for key,value in envelope(g).items(): times[key].append(value)
        if last is not None: times["between"].append(g[0]["ts"]-last)
        last=g[-1]["ts"]+g[-1]["dur"]
        keep=[v["name"] for v in g]
        if "r" not in opts:
            assert all("_route_norm_m28" not in name for name in keep)
        for k,needle,n in [("router_norm",router,48),("gate",head,48),
                           ("tail",tail,48),("hidden","_hidden_linear",47)]:
            v=[a["dur"] for a in g if needle in a["name"]]
            assert len(v)==n,(k,len(v))
            nodes[k].extend(v)
            if k!="hidden": keep=[k if needle in name else name for name in keep]
        h=hashlib.sha256(json.dumps(keep).encode()).hexdigest()
        if common is None: common=h
        assert common==h
    return dict(n=len(graphs),nodes=len(graphs[0]),signature=signature,other_nodes=common,edits=opts,
                intervals={k:describe(v) for k,v in times.items()},
                components={k:describe(v) for k,v in nodes.items()})


def anchors(gpu,expected=None):
    """Do not mistake a missing standalone histogram for missing dispatch."""
    legacy=[i for i,v in enumerate(gpu) if "topkGatingSoftmax" in v["name"]]
    fused=[i for i,v in enumerate(gpu) if "select8<" in v["name"]]
    assert (len(legacy),len(fused)) in ((192,0),(0,192)),(len(legacy),len(fused))
    if expected is not None:
        assert bool(fused)==expected
    return legacy or fused,bool(fused)


def product_signature(graphs,mode):
    tune={160:256,164:272,168:336}[mode]
    head="selected_mv<2,0,5,4>"
    tail=f"tail16<60,4,5,{tune}>"
    assert len(graphs)==127
    for group in graphs:
        names=[x["name"].replace(" ","") for x in group]
        assert sum(head in k for k in names)==48 and sum(tail in k for k in names)==48
    return dict(gate=head,tail=tail,sites_each=127*48)


def prefill(gpu,*,positions=None,expected=None):
    tops,fused=anchors(gpu,expected)
    totals=collections.defaultdict(list)
    chunks=[collections.Counter() for _ in range(4)]
    names=collections.Counter()
    for index,i in enumerate(tops):
        def name(j): return gpu[i+j]["name"]
        assert name(-2).startswith("_rmsnorm")
        assert "Cijk" in name(-1)
        gate=next(j for j in range(1,23) if name(j).startswith(("_square_panels","_panel","_product","_partial","_wide","_gate")))
        assert name(gate+1).startswith("_encode_product")
        down=next(j for j in range(gate+2,gate+7) if name(j).startswith(("_down_projection","_down_scale","_output","_product","_partial","_store4")))
        end=down+1
        combined=name(end).startswith("_merged_norm")
        gathered=name(end).startswith("_mix")
        assert combined or gathered,name(end)
        if not combined:
            end+=1
            assert name(end).startswith("_rmsnorm"),name(end)
        if index%48!=47: assert name(end+1).startswith("_tile_panel_gemm"),name(end+1)
        groups={"post_norm":[-2],"router":[-1],"topk":[0],
                "dispatch":[*range(1,gate),*range(gate+2,down)],
                "gate_swiglu":[gate],"encode":[gate+1],"down":[down],
                "weighted_merge_and_next_norm":list(range(down+1,end+1))}
        assert sorted(j for idx in groups.values() for j in idx)==list(range(-2,end+1))
        if fused:
            assert gate==4 and all(n in name(j) for j,n in enumerate(["scan","starts","scatter"],1))
            # The selection time also includes building the per-CTA histogram.
            names["select8_with_histogram"]+=1
        elif "histogram" in name(1):
            assert all(n in name(j) for j,n in enumerate(["histogram","scan","starts","scatter"],1))
        else:
            assert any("radix_sort" in name(j) for j in groups["dispatch"])
            assert any("searchsorted" in name(j) for j in groups["dispatch"])
        names["joint" if combined else "separate"]+=1
        current={}
        for k,idx in groups.items():
            current[k]=sum(gpu[i+j]["dur"] for j in idx)
        for k,val in envelope(gpu[i-2:i+end+1]).items(): current["whole_"+k]=val
        for k,val in envelope(gpu[i-1:i+end+1]).items(): current["router_to_norm_"+k]=val
        if positions is not None:
            positions.append(current)
        for k,v in current.items():
            totals[k].append(v)
            chunks[index//48][k]+=v/1000
    return dict(counts=names,chunk_ms=chunks,components={k:describe(v) for k,v in totals.items()})


def collect(folder,pair=0):
    runs,plan=split(folder/"requests.json")
    samples=read(folder/"paired-profiles.json")
    count=plan.get("pool_pairs",1)
    assert samples["separate"] and len(samples["runs"])==2*count and len(runs)==2
    assert 0<=pair<count
    by={}
    for j,(arm,r) in enumerate(runs.items()):
        slot=2*pair+j
        x=samples["runs"][slot]
        assert x["arm"]==arm and x["file"]==f"ffn-{slot}.trace.json"
        a=x["profiled"]["audit"]
        assert a["graph_replays"]==127 and a["pv"]["calls"]==192
        assert all(a[k]==r["samples"][0]["audit"][k] for k in
            ("decode_mv","producer","decode_pages","expert_next","mixer","norm_router","wave_tail","hidden_qkv"))
        raw=folder/x["file"]
        gpu,graphs=visits(raw)
        opts=""
        if plan.get("decode_pair"):
            assert a["ffn_graph"]==r["samples"][2*pair]["audit"]["ffn_graph"]
            if j and plan["decode_pair"]!="duplicate": opts=plan["decode_pair"]
        d=decode(graphs,opts)
        is_new=arm.removesuffix("+cross") in ("p_top8","p_issue")
        z=prefill(gpu,expected=is_new)
        if is_new:
            assert a["pv"]["calls"]==192 and z["counts"]["select8_with_histogram"]==192
            z["selection_symbol"]=gpu[anchors(gpu,True)[0][0]]["name"]
        if j and plan.get("packed_decode") in (160,164,168):
            d["handoff"]=product_signature(graphs,plan["packed_decode"])
        assert z["counts"]["joint"]==(188 if arm.endswith("+cross") else 0)
        by[arm]=dict(file_sha=sha(raw),prefill=z,decode=d)
        del gpu,graphs
    assert len({entry["decode"]["other_nodes"] for entry in by.values()})==1
    expected=2 if plan.get("decode_checked") else 1
    assert len({entry["decode"]["signature"] for entry in by.values()})==expected
    return dict(study=plan["study"]["source"],requests=sha(folder/"requests.json"),
                trace_index=sha(folder/"paired-profiles.json"),arms=by)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    result=collect(args.folder)
    for arm,z in result["arms"].items():
        for key in ("prefill","decode"):
            print(arm,key,{k:round(v["sum_ms"],3) for k,v in z[key]["components"].items()})
    with args.output.open("x") as f:
        json.dump(result,f,indent=1,allow_nan=False)
