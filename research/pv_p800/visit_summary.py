"""Cross-check interval theory, production budget and producer permutation traces.

This file consumes only host-side summaries. Sampling the error offline and
timing the historical kernel are different experiments. A timing trace must
not be taken as a model-quality assertion.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from visit_geometry import Visit

CONTEXTS = (24576,32768)
ARMS = {"float","linear","visit_plain","preordered","visit"}


def load(p):
    return json.loads(p.read_bytes())


def check_bounds(support,oracle):
    assert support["domains"]==oracle["domains"] and len(support["domains"])==7
    assert support["relative_l2"]==.004 and support["per_kv"]==.006 and support["heads"]==4
    assert set(support["diagnostics"])==set(support["domains"])
    for key,info in support["diagnostics"].items():
        assert info["source"]==oracle["sha"][key]
        assert info["checked"]==26880 and not info["loose"] and info["violation"]<1.e-6
    assert {t:sum(c["panels"] for c in a.values()) for t,a in
            (("old",oracle["constrained"]),("deployed",oracle["production"]["exposure"]))}==dict(old=1129,deployed=1100)
    assert set(support["methods"])=={"legacy","dense","two"}
    for kind,rows in support["methods"].items():
        assert len(rows["selection"])==96
        for i,rec in enumerate(rows["selection"]):
            n=24 if i<48 else 37
            caps=[Visit(*x).validate(n) for x in rec["indices"]]
            assert len(caps)==4 and all(not v.d or kind=="two" for v in caps)
            assert sum(v.length for v in caps)==rec["feasible"]<=rec["optimistic"]<=4*n
            assert 0<=rec["max_layer"]<=.004 and 0<=rec["max_head"]<=.006
            ctx=str(CONTEXTS[i//48])
            for k in ("feasible","optimistic"):
                assert rows["summary"][k][ctx]["per_layer"][i%48]==rec[k]
            if kind=="legacy":
                assert rec["feasible"]<=oracle["constrained"][ctx]["per_layer"][i%48]<=rec["optimistic"]


def collect(path,support,oracle):
    traces={t:load(path/(t+".json")) for t in ("actual","linked","relaxed")}
    root=traces["linked"]
    assert len(set(root["binaries"].values()))==2 and root["binaries"]["pinned"].startswith("d7022af7")
    report=dict(binaries=root["binaries"],board=root["board"],scope="K640 main, before repairs, graph",
                trials={},medians_ms={})
    for tag,run in traces.items():
        linked=tag=="linked"
        assert run["board"]==root["board"] and run["binaries"]==root["binaries"]
        assert run["actual_selection"]==(tag!="relaxed")
        assert set(map(int,run["rows"]))==set(range(96,192))
        arms=ARMS|({"deployed"} if linked else set())
        summary={}
        table={}
        for i in range(96,192):
            r=run["rows"][str(i)]
            assert r["exact_before_after"] and set(r["timing"])==arms
            ctx=str(CONTEXTS[(i-96)//48])
            n=24 if i<144 else 37
            if tag!="relaxed":
                assert r["visits"]==support["methods"]["two"]["selection"][i-96]["indices"]
            else:
                assert all(Visit(*v).validate(n).length==8 for v in r["visits"])
            if linked:
                assert sum(x[1] for x in r["deployed"])==oracle["production"]["exposure"][ctx]["per_layer"][i%48]
            for t,metrics in r["timing"].items():
                vals=metrics["samples_ms"]
                assert len(vals)==9 and all(math.isfinite(m) and m>0 for m in vals)
                assert metrics["ms"]==median(vals)
            table[i]={t:r["timing"][t]["ms"] for t in sorted(arms)}
            table[i].update(repairs=r["repair_flags"],spans=sum(1 for v in r["visits"] if v[3]),
                            panels=sum(Visit(*v).length for v in r["visits"]))
        for label,lo,hi in (("24576",96,144),("32768",144,192),("total",96,192)):
            summary[label]={k:sum(table[i][k] for i in range(lo,hi)) for k in table[lo]}
        report["medians_ms"][tag]=table
        report["trials"][tag]=dict(sums=summary,sha=hashlib.sha256((path/(tag+".json")).read_bytes()).hexdigest())
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,help="Directory holding support.json")
    p.add_argument("bench",type=Path,help="Directory holding actual, linked and relaxed JSONs")
    p.add_argument("evidence",type=Path)
    a=p.parse_args()
    doc=load(a.source/"support.json")
    ref=load(a.evidence/"oracle.json")
    check_bounds(doc,ref)
    result=collect(a.bench,doc,ref)
    for name,obj in result["trials"].items():
        print(name,{k:round(v,4) for k,v in obj["sums"]["total"].items()})
    for path,data in (("support",doc),("visit",result)):
        (a.evidence/(path+".json")).write_bytes((json.dumps(data,allow_nan=False,separators=(",",":"))+"\n").encode())
