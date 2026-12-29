"""Compare M155 matched controls across two *processes*, not a causal
estimate for capture order. Only the four cells inside one process are an
intervention. Traces are separate from timed samples.
"""
import argparse
import json
from pathlib import Path
from statistics import fmean


def read(directory,name):
    return json.loads((directory/(name+".json")).read_bytes())


def audit(directory,first="m155dev",second="m155rev"):
    key=None
    rows={}
    for rev,name in enumerate((first,second)):
        x=read(directory,name)
        d=read(directory,name+"-cross")
        assert x["n"]==16 and x["graph_replays"]==127 and x["natural"]
        assert x["source"]==d["stage"] and x["commit"]==d["study"]
        assert d["diagnostic"] and d["matched"]==64 and d["candidate_first"]==bool(rev)
        g=x["decode_capture"]
        assert g["capture_slots"]==[rev,1-rev] and g["distinct_pool"]
        assert g["mode"]=="rgt" and g["overrides"]["tail"]["mode"]==64
        assert g["counts"]==dict.fromkeys("rgt",48)
        now=(x["bus"],x["commit"],d["control"],*[g[k] for k in
             ("counts","overrides","decode_validation","shared_dw","after_moe_index")])
        if key is None: key=now
        assert key==now
        dec=d["phase_ms"]["decode_s"]
        assert abs(dec["saved"]-dec["prefill_effect"]-dec["slot_effect"])<1e-5
        tr=d["traces"]
        assert set(tr)=={"hotpot","squad","lookup"}
        stats={}
        for part in ("attention","split_merge","router","gate","tail","hidden","o_projection","prepare","o_ready","outer"):
            periods=[]
            counts=[]
            for t in tr.values():
                assert t["requests"]==d["stage"]
                c,q=[t["arms"][n]["components"][part] for n in ("s296","p_u1+cross")]
                diff=[i-j for i,j in zip(c["by_site_ms"],q["by_site_ms"],strict=True)]
                assert abs(sum(diff)-t["trace_saved_ms"][part])<1.e-6
                assert c["n"]==q["n"]==len(diff)
                periods.append(diff)
                counts.append(float(sum(diff)))
            site_means=[fmean(w)/127*1000 for w in zip(*periods,strict=True)]
            stats[part]=dict(mean_ms=fmean(counts),domain_range_ms=[min(counts),max(counts)],
                 mean_us_per_call=fmean(site_means),sites=len(site_means),faster_sites=sum(i>0 for i in site_means),
                 sign_agreement=sum(min(w)>0 or max(w)<0 for w in zip(*periods,strict=True)))
        traces={k:fmean(x[k] for x in tr.values()) for k in ("edited_sum_ms","untouched_sum_ms")}
        rows[name]=dict(reverse=bool(rev),measured=x["source"],interventions=d["observations"],
             slot=dec,traces=traces,groups=stats)
    return dict(diagnostic=True,observational_between_processes=True,
                matched_kernels=True,timed_cases=16,crossed_cases=64,domains_per_trace=3,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    res=audit(a.directory)
    with a.output.open("x",encoding="utf8") as f:
        json.dump(res,f,indent=1,allow_nan=False)
        f.write("\n")
