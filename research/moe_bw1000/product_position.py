"""M188. Verify executable identities, separate capture position and treatment.

Only the order of allocation changes between the two protocols. A new
process also changes addresses and clocks. This is not an instrument for
identifying the causal effect of address modulo, cache state or clock.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import statistics as st

from ffn_product_link import capture_slots
from graph_drift import exclusive,groups
from paired_trace import visits
from tally import read,sha,save


def links(base,trial):
    assert base["ref"]==trial["ref"] and base["decode_pair"]==trial["decode_pair"]=="rgt"
    assert base["arms"]==trial["arms"]==["s296","p_u1+cross"]
    assert base["packed_decode"]==64 and trial["packed_decode"]==164
    old=trial["mirror_product"]
    assert old["commit"]==base["study"]["source"]
    assert base["decode_checked"]["compact"]["sha256"]==old["report"]
    assert base["decode_checked"]["routers"]==trial["decode_checked"]["routers"]
    previous=base["proof"]["libraries"]
    lib=trial["proof"]["libraries"]
    assert previous["ffn_route"]==lib["ffn_route"]
    assert all(base["proof"][name]==trial["proof"][name] for name in ("binaries","norm"))
    assert set(old["libraries"])=={"ffn_tail","ffn_rank"}
    assert all(old["libraries"][k]==previous[k] for k in old["libraries"])
    return dict(prior=old["libraries"],product={k:lib[k] for k in ("ffn_product","ffn_tail")},
                router=lib["ffn_route"],shared_prefill=True,shared_norm=True,
                same_expert_index=base["decode_checked"]["index"]==trial["decode_checked"]["index"])


def folded(x):
    """Return old - new for four captures indexed by slot, not time."""
    assert len(x)==4
    return (x[1]+x[2]-x[0]-x[3])*.5


def select(rows,ids):
    return [st.fmean(row[i] for i in ids) for row in rows]


def extract(folder,case,proof):
    """127 replays per trace. Do not count shared spans twice."""
    expected=list(groups("rgt"))
    keep=[i for i,(v,_) in enumerate(expected) if v not in ("gate","tail")]
    view=[]
    reference=None
    for slot,trace in enumerate(proof["captures"],1):
        file=folder/f"ffn-product-{slot}-dev{case}.trace.json"
        assert trace["slot"]==slot and trace["trace"]==sha(file)
        _,graphs=visits(file)
        assert len(graphs)==127
        sites=[]
        for g in graphs:
            assert len(g)==len(expected)==436
            names=[g[i]["name"] for i in keep]
            if reference is None: reference=names
            assert names==reference
            assert all(tag is None or tag in e["name"] for (_,tag),e in zip(expected,g))
            assert sum(trace["head"] in e["name"].replace(" ","") for e in g)==48
            assert sum(trace["tail"] in e["name"].replace(" ","") for e in g)==48
            span,_=exclusive(g)
            sites.append([span[i] for i in range(len(g))])
        view.append(sites)
    results={}
    ids=defaultdict(list)
    for i,(name,_) in enumerate(expected): ids[name].append(i)
    for label,positions in ids.items():
        rows=[select(table,positions) for table in view]
        diff=list(map(folded,zip(*rows)))
        per_layer=[folded([st.fmean(record[k] for record in table) for table in view]) for k in positions]
        total=sum(diff)*len(positions)/1000
        assert abs(total-proof["saved"][label])<1.e-6
        results[label]=dict(ms=total,sites=len(positions),
            faster_sites=sum(t>0 for t in per_layer),median_layer_us=st.median(per_layer),
            faster_steps=sum(x>0 for x in diff),median_step_per_site_us=st.median(diff),
            first_us=diff[0],last_us=diff[-1])
    return dict(task=proof["domain"],unchanged_names=len(keep),by_label=results)


def check(job,base,saved):
    q=read(saved)
    def plan(p):return read(p/"ffn-plan.json")
    p=plan(job)
    proof=links(plan(base),p)
    assert proof["same_expert_index"]
    assert q["verified"] and q["matching_generations"]==64 and q["packed"]==164
    assert q["pair"]==sha(job/"requests.json") and q["study"]==p["study"]["source"]
    assert q["seal"]==sha(job/"ffn-product.json")
    assert q["prior"]==p["mirror_product"] and q["replays"]==127
    order=capture_slots(p.get("prior_first",False))
    assert read(job/"requests.json")["ffn_graphs"]["capture_slots"]==order
    traces=[extract(job,i,t) for i,t in enumerate(q["separate_traces"])]
    component={k:st.fmean(t["saved"][k] for t in q["separate_traces"])
                     for k in q["separate_traces"][0]["saved"]}
    return dict(capture=order,study=q["study"],bus=q["bus"],source=sha(saved),
        code=proof,timings=q["timings"],traces=traces,active_difference=component)


def combine(a,b):
    assert a["capture"]==capture_slots(False) and b["capture"]==capture_slots(True)
    assert a["code"]==b["code"] and a["bus"]==b["bus"]
    x,y=[q["active_difference"] for q in (a,b)]
    return dict(graph_ms=st.fmean(q["timings"]["decode_s"]["net_ms"] for q in (a,b)),
                edited_trace_ms=st.fmean(i["tail"]+i["gate"] for i in (x,y)),
                unedited_trace_ms=st.fmean(sum(v for k,v in i.items()
                    if k not in ("gate","tail","between_ms","idle_ms","overlap_ms")) for i in (x,y)),
                marginal_ms={k:(x[k]+y[k])*.5 for k in x},
                contrast_ms={k:(x[k]-y[k])*.5 for k in x})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--base",type=Path)
    p.add_argument("--job",type=Path)
    p.add_argument("--audit",type=Path)
    p.add_argument("--contrast",type=Path,nargs=2)
    a=p.parse_args()
    assert __debug__ and not a.output.exists()
    if a.contrast:
        result=combine(*(read(f) for f in a.contrast))
        print(result["graph_ms"],result["edited_trace_ms"],result["unedited_trace_ms"])
    else:
        result=check(a.job,a.base,a.audit)
        print(result["capture"],result["active_difference"])
    save(a.output,result)
