"""Reduce a separate natural request's MUSA trace using the worker dispatch audit."""
import argparse
import collections
import json
import statistics
from pathlib import Path


def summarize(trace, audit):
    info=json.loads(audit.read_text())
    assert info["graph_replays"]==127 and info["replaced"]==0
    pv=info["pv"]
    assert pv["active"] and not pv["scan"]
    ids=pv["used"]
    guard="fp_hashes" in pv
    times=collections.defaultdict(list)
    with trace.open() as f:
        events=json.load(f)["traceEvents"]
    cut,=[e["ts"] for e in events if e.get("name")=="FLAGOS_S5000_DECODE_BEGIN"]
    kernels=sorted((e for e in events if e.get("cat")=="kernel"),key=lambda e:e["ts"])
    matches={"write":"fused_writeback(", "pack_frozen":"_musa_prefill_pack_paged_kv",
             "calibrate_pages":"_page_stats", "calibrate_reduce":"_affine",
             "pack_pv":"_prepare", "history":"history_q160_cached_anchor",
             "tail_frozen":"causal_q96_one_producer", "tail_pv":"causal_q96_pv_guard"}
    split=any("fused_writeback<0>" in e["name"] and e["ts"]<cut for e in kernels)
    if split:
        for i,name in enumerate(("write_q","write_k","write_v")):
            matches[name]=f"fused_writeback<{i}>"
    counts=collections.Counter()
    by_phase={"prefill":0., "decode":0.}
    for event in kernels:
        phase="prefill" if event["ts"]<cut else "decode"
        by_phase[phase]+=event["dur"]*1.e-3
        if phase=="decode":
            continue
        counts[event["name"].split("<")[0][:90]]+=1
        for key,pattern in matches.items():
            match = event["name"]==pattern if key=="pack_pv" else pattern in event["name"]
            if match:
                times[key].append(event)
    if split:
        assert not times["write"]
        for k in ("write_q","write_k","write_v"):
            assert len(times[k])==192
        for i in range(192):
            parts=[times[k][i] for k in ("write_q","write_k","write_v")]
            assert parts[0]["ts"]<parts[1]["ts"]<parts[2]["ts"]<times["history"][i]["ts"]
            times["write"].append(dict(ts=parts[0]["ts"],dur=sum(v["dur"]for v in parts)))
    print("matched",{k:len(v) for k,v in times.items()})
    if len(times["history"])!=192 or len(times["pack_pv"])!=sum(map(len,ids.values())):
        print(counts.most_common(36))
    if guard:
        # Both new tail images use the causal_q96_pv_guard symbol. Their
        # preceding stage kernels differ, so verify the per-layer sequence.
        assert len(times["tail_frozen"])==0 and len(times["tail_pv"])==192
        tails=times["tail_pv"]
        stages=sorted(times["pack_frozen"]+times["pack_pv"],key=lambda e:e["ts"])
        assert len(stages)==len(tails)==len(times["history"])
        times["tail_pv"]=[]
        for i,(s,h,t) in enumerate(zip(stages,times["history"],tails)):
            assert s["ts"]<=h["ts"]<=t["ts"]
            low=i%48 in ids.get(str((1+i//48)*8192),[])
            assert (s["name"]=="_prepare")==low
            times["tail_pv" if low else "tail_frozen"].append(t)
    result={"diagnostic_only":True, "matched_fp_hashes":pv.get("fp_hashes"), "variant":pv["variant"], "hashes":pv["hashes"],
            "protected":pv["protected"],"kernel_sum_ms":by_phase,"per_chunk":{},
            "raw_us":{k:[round(e["dur"],4) for e in v] for k,v in times.items()}}
    for i in range(4):
        ctx=str((i+1)*8192)
        active=ids.get(ctx,[])
        n=len(active)
        a=48*i
        before=sum(len(ids.get(str(j*8192),[])) for j in range(1,i+1))
        z=a-before
        def span(k,index,length):
            v=times[k][index:index+length]
            assert len(v)==length,(k,index,length)
            return v
        history=span("history",a,48)
        tail_old=span("tail_frozen",z,48-n)
        tail_new=span("tail_pv",before,n)
        tail=sorted(tail_old+tail_new,key=lambda e:e["ts"])
        # Confirm that the per-layer policy matches kernel names in the trace.
        for j in range(48):
            assert ("causal_q96_pv_guard" in tail[j]["name"])==(guard or j in active)
            assert history[j]["ts"]<=tail[j]["ts"]
        groups=dict(write=span("write",a,48),pack_frozen=span("pack_frozen",z,48-n),
                    pack_pv=span("pack_pv",before,n),
                    history_pv=[e for j,e in enumerate(history) if j in active],
                    history_frozen=[e for j,e in enumerate(history) if j not in active],
                    tail_frozen=tail_old,tail_pv=tail_new)
        if split:
            for k in ("write_q","write_k","write_v"):
                groups[k]=span(k,a,48)
        if i==1:
            for k in ("calibrate_pages","calibrate_reduce"):
                groups[k]=span(k,0,n)
        s=result["per_chunk"][ctx]={}
        for key, subset in groups.items():
            v=[e["dur"] for e in subset]
            s[key]=dict(count=len(v),total_ms=sum(v)*.001,
                        median_us=statistics.median(v) if v else None)
    assert all(len(v)==sum(rec.get(k,{}).get("count",0) for rec in result["per_chunk"].values())
               for k,v in times.items() if k!="history")
    assert len(times["history"])==192
    if guard:
        for s in [result["raw_us"],*result["per_chunk"].values()]:
            for k in ("history","pack","tail"):
                if k+"_frozen" in s:
                    s[k+"_matched"]=s.pop(k+"_frozen")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    result=summarize(a.folder/"pv-trace.json",a.folder/"trace-audit.json")
    for ctx,values in result["per_chunk"].items():
        print(ctx,{k:round(v["total_ms"],3) for k,v in values.items()})
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
