"""M182. Verify five graph slots and separately account for the four matched captures."""
import argparse
from itertools import product
from pathlib import Path
import statistics as st

from tally import read,split,sha,save
from paired_trace import visits
from graph_drift import summarize
from ffn_product_link import GRAPH_ORDER


def stats(rows):
    """One row per prompt in logical slot order. Positive deltas favor the product."""
    assert len(rows)==16 and all(len(x)==4 and min(x)>0 for x in rows)
    d=[((b-a)+(c-z))/2 for a,b,c,z in rows]
    times=list(map(st.fmean,zip(*rows)))
    blocks=[st.fmean(d[i:i+4]) for i in range(0,len(d),4)]
    # All 4^4 block resamples, only four independent scheduling periods.
    draws=sorted(st.fmean(v) for v in product(blocks,repeat=4))
    return dict(capture_ms=times,prior_ms=st.fmean(times[1:3]),
                product_ms=st.fmean(times[::3]),net_ms=st.fmean(d),
                median_saved_ms=st.median(d),wins=sum(x>0 for x in d),
                first_ms=times[1]-times[0],second_ms=times[2]-times[3],
                blocks_ms=blocks,block_interval_ms=[draws[6],draws[249]])


def traces(folder,case,r0,graph_id,packed):
    profile=read(folder/f"product-profiles-dev{case}.json")
    assert len(profile["runs"])==4 and profile["separate"]
    assert r0["domain"]==profile["domain"]
    result=[]
    for slot,test in enumerate(profile["runs"],1):
        r=test["profiled"]
        assert test["arm"]=="p_u1+cross"
        assert all(r[k]==r0[k] for k in ("input_hash","output_hash"))
        assert r["audit"]["ffn_graph"]==dict(slot=slot,proof=graph_id,mode="rgt")
        assert r["audit"]["graph_replays"]==127 and r["audit"]["pv"]["calls"]==192
        file=folder/f"ffn-product-{slot}-dev{case}.trace.json"
        assert test["file"]==file.name
        gpu,graphs=visits(file)
        trial=slot in (1,4)
        head="selected_mv<2,0,5,4>" if trial else "selected_mv<2,0,0,4>"
        tune={160:256,164:272,168:336}[packed] if trial else 0
        last=f"tail16<60,4,5,{tune}>"
        for g in graphs:
            names=[x["name"].replace(" ","") for x in g]
            assert sum(head in k for k in names)==48 and sum(last in k for k in names)==48
        x=summarize(graphs,"rgt")
        ms={k:v["ms"] for k,v in x["components"].items()}
        ms.update({k:x[k] for k in ("overlap_ms","between_ms","idle_ms")})
        result.append(dict(trace=sha(file),slot=slot,head=head,tail=last,ms=ms))
        del x,gpu,graphs
    times=[v["ms"] for v in result]
    delta={k:(times[1][k]-times[0][k]+times[2][k]-times[3][k])/2 for k in times[0]}
    changed=delta["gate"]+delta["tail"]
    return dict(domain=r0["domain"],captures=result,saved=delta,edited=changed,
                remainder=sum(delta.values())-changed)


def audit(folder):
    runs,plan=split(folder/"requests.json")
    s=read(folder/"requests.json")
    source=folder/"ffn-product.json"
    extra=read(source)
    assert plan["mirror_product"] and plan["task"]=="natural" and not plan.get("panel")
    assert plan["audit_dev"] and plan["packed_decode"] in (160,164,168)
    assert list(runs)==["s296","p_u1+cross"]
    assert all(x["natural"] and len(x["samples"])==16 for x in runs.values())
    assert extra["matched"]==len(extra["rows"])==64 and extra["diagnostic"] and extra["verified"]
    assert extra["hold_prefill"] and tuple(extra["regimes"])==GRAPH_ORDER
    captions=s["ffn_graphs"]
    from ffn_product_link import capture_slots
    assert captions["capture_slots"]==capture_slots(plan.get("prior_first",False))
    identity=captions["id"]
    match=[]
    for i in range(16):
        seq=extra["rows"][i*4:i*4+4]
        assert [q["cell"] for q in seq]==[(i+v)%4 for v in (0,1,3,2)]
        for r in seq:
            assert r["prompt"]==i and r["replays"]==127 and r["slot"]==1+r["cell"]
            assert r["arm"]=="p_u1+cross"
            assert r["graph"]==dict(slot=r["slot"],mode="rgt",proof=identity)
        for k in ("input_hash","output_hash"):
            assert len({run["samples"][i][k] for run in runs.values()})==1
        match.append(sorted(seq,key=lambda r:r["slot"]))
    answer=dict(diagnostic=True,verified=True,study=plan["study"]["source"],
                bus=plan["decode_checked"]["bus"],seal=sha(source),
                prior=plan["mirror_product"],capture=identity,
                packed=plan["packed_decode"],pair=sha(folder/"requests.json"),
                matching_generations=len(extra["rows"]),panels=GRAPH_ORDER,
                capture_order=captions["capture_slots"],
                replays=127,proof=plan["decode_checked"]["compact"]["sha256"],
                intervals="4 consecutive prompts per block, all 256 block bootstraps",
                timings={},separate_traces=[])
    for metric in ("prefill_s","decode_s","wall_s"):
        answer["timings"][metric]=stats([[1000*r[metric] for r in seq] for seq in match])
    for i in range(3):
        answer["separate_traces"].append(traces(folder,i,runs["p_u1+cross"]["samples"][i],
                                                identity,plan["packed_decode"]))
    assert {v["domain"] for v in answer["separate_traces"]}=={"lookup","squad","hotpot"}
    return answer


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("save",type=Path)
    a=p.parse_args()
    record=audit(a.folder)
    save(a.save,record)
    for k,t in record["timings"].items(): print(k,t["net_ms"],t["block_interval_ms"],t["wins"])
    for t in record["separate_traces"]:print(t["domain"],t["edited"],t["remainder"])
