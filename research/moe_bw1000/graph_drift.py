"""M91. Does a shorter MoE interval translate into a shorter 127-step Decode?

Use independent traces only to locate differences. Per-graph totals include
all 436 nodes, launch gaps are kept separate, no event-counter sum or
subtraction is used to correct the production time.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import statistics as st
import json

from paired_trace import visits,decode
from tally import read,sha,split,save
from screening import by_order


def groups(opts):
    # Start after two input gathers, layer-0 norm and the first QKV GEMV.
    cycle=[
        ("prepare","_produce"),
        ("attention","page_pair_serial"),
        ("split_merge","_packet_plus_one"),
        ("o_ready","_o_rows"),
        ("o_projection","_decode_gemv"),
        ("router","_route_norm_m28" if "r" in opts else "_route_norm"),
        ("gate","selected_mv" if "g" in opts else "rank_wave_mv"),
        ("tail","tail16" if "t" in opts else "tail_wave_mv"),
        ("hidden","_hidden_linear"),
    ]
    yield from [("outer",None),("outer",None),("outer","_rmsnorm"),("outer","_decode_gemv")]
    yield from cycle*47
    yield from cycle[:-1]
    yield ("outer","_rmsnorm")


def exclusive(g):
    # Some clocks report sub-microsecond overlaps even on dependent nodes.
    # Charge the shared interval to neither operation. Reconcile the entire
    # union without assuming which operation owned the ambiguous time.
    endpoints=[]
    for i,v in enumerate(g):
        endpoints.extend([(v["ts"],1,i),(v["ts"]+v["dur"],-1,i)])
    live=set()
    spans=[0.]*len(g)
    shared=0.
    last=g[0]["ts"]
    for t,op,i in sorted(endpoints):
        if len(live)==1: spans[next(iter(live))]+=t-last
        elif live: shared+=t-last
        if op>0: live.add(i)
        else: live.remove(i)
        last=t
    assert not live
    return spans,shared


def summarize(graphs,opts):
    d=decode(graphs,opts)
    expected=list(groups(opts))
    assert d["nodes"]==len(expected)==436 and len(graphs)==127
    slots=defaultdict(list)
    for i,(group,tag) in enumerate(expected):
        if tag: assert tag in graphs[0][i]["name"],(i,tag)
        slots[group].append(i)
    lengths,common=zip(*(exclusive(g) for g in graphs))
    comp={}
    for k,sites in slots.items():
        active=[sum(v[i] for i in sites) for v in lengths]
        by_site=[sum(v[i] for v in lengths)/1000 for i in sites]
        comp[k]=dict(n=len(sites),ms=sum(by_site),
                     by_site_ms=by_site,by_epoch_ms=[sum(active[i:i+32])/1000 for i in range(0,127,32)])
    span=d["intervals"]["span"]["sum_ms"]
    total=sum(v["ms"] for v in comp.values())
    assert abs(d["intervals"]["union"]["sum_ms"]-total-sum(common)/1000)<1e-6
    return dict(components=comp,span_ms=span,other_nodes=d["other_nodes"],
                idle_ms=d["intervals"]["idle"]["sum_ms"],
                overlap_ms=sum(common)/1000,
                between_ms=d["intervals"]["between"]["sum_ms"])


def extract(folder,pair=0,*,prompt=None):
    runs,plan=split(folder/"requests.json")
    assert len(runs)==2 and not plan.get("standalone")
    assert prompt in (None,0,1,2)
    suffix="" if prompt is None else "-dev"+str(prompt)
    profile=read(folder/("paired-profiles"+suffix+".json"))
    count=plan.get("pool_pairs",1)
    assert len(profile["runs"])==2*count and profile["separate"]
    assert 0<=pair<count
    tests={}
    edits=plan.get("decode_pair") or ""
    for i,(arm,run) in enumerate(runs.items()):
        slot=pair*2+i
        attach=profile["runs"][slot]
        p=folder/attach["file"]
        assert attach["arm"]==arm and attach["file"]==f"ffn-{slot}{suffix}.trace.json"
        assert attach["profiled"]["audit"]["graph_replays"]==127
        if prompt is not None:
            assert plan.get("dev_crossover") and profile["domain"]==run["samples"][prompt]["domain"]
            for k in ("input_hash","output_hash"):
                assert attach["profiled"][k]==run["samples"][prompt][k]
        chosen=[x for x in run["samples"] if x["pair"]//2%count==pair]
        if edits: assert attach["profiled"]["audit"]["ffn_graph"]==chosen[0]["audit"]["ffn_graph"]
        gpu,graphs=visits(p)
        stats=summarize(graphs,edits if i and edits!="duplicate" else "")
        stats.update(file=sha(p),timed_ms=1000*st.fmean(x["decode_s"] for x in chosen))
        tests[arm]=stats
        del gpu,graphs
    a,b=tests.values()
    assert a["other_nodes"]==b["other_nodes"]
    modified=[v for k,v in (("r","router"),("g","gate"),("t","tail")) if edits!="duplicate" and k in edits]
    deltas={k:v["ms"]-b["components"][k]["ms"] for k,v in a["components"].items()}
    first,second=runs.values()
    q=[1000*(x["decode_s"]-y["decode_s"]) for x,y in zip(first["samples"],second["samples"],strict=True)
       if x["pair"]//2%count==pair]
    return dict(study=plan["study"]["source"],requests=sha(folder/"requests.json"),
                timing=by_order(q),reverse=bool(pair%2 or plan.get("candidate_first")),edits=edits,
                trace_saved_ms={**deltas,"span":a["span_ms"]-b["span_ms"],
                                "between":a["between_ms"]-b["between_ms"]},
                edited_sum_ms=sum(deltas[k] for k in modified),
                untouched_sum_ms=sum(v for k,v in deltas.items() if k not in modified),arms=tests)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("folders",nargs="+",type=Path)
    args=p.parse_args()
    assert len({f.name for f in args.folders})==len(args.folders)
    out={}
    for d in args.folders:
        n=read(d/"ffn-plan.json").get("pool_pairs",1)
        for pair in range(n):
            key=d.name if n==1 else f"{d.name}.{pair}"
            r=out[key]=extract(d,pair)
            print(key,r["edits"],[round(z,3) for z in (r["timing"]["saved_ms"],r["edited_sum_ms"],
                  r["untouched_sum_ms"],r["trace_saved_ms"]["span"],r["trace_saved_ms"]["between"])],flush=True)
    save(args.output,out)
