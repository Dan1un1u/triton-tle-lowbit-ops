"""Compare M197 and M208 beside the registered Gate and optionally bind DTK counters."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics as st

from ffn_recipe import COL_GATE,validate_grid
from flow import machine
from summary import timing


def pair(tests,metric,base,key,n):
    prefix="gate_" if metric=="parts" else ""
    data=[]
    for t in tests:
        entry=t[metric]
        assert entry["graph_batch"]==3
        x=timing(entry)
        a,b=x[prefix+base],x[prefix+key]
        assert len(a)==len(b)==n and min(a+b)>0
        diff=[u-v for u,v in zip(a,b,strict=True)]
        data.append(dict(site=t["site"],us=st.median(b),control_us=st.median(a),
                         median_gain_us=st.median(diff),wins=sum(v>0 for v in diff),
                         ordered_gain_us=[st.median(diff[k::2]) for k in (0,1)]))
    return dict(sites=data,us=st.fmean(x["us"] for x in data),
                control_us=st.fmean(x["control_us"] for x in data),pairs=4*n,
                wins=sum(x["wins"] for x in data))


def report(lab,profile=None):
    assert lab["verified"] and lab["rounds"]>=17
    validate_grid("p_issue",lab)
    trials=lab["tests"]
    assert [t["site"] for t in trials]==[0,60,120,191]
    assert lab["binaries"]["p_top8"]==lab["binaries"]["p_u1"]
    assert all(t["timed_output_exact"] for t in trials)
    keys=["p_issue",*(n for n in COL_GATE if n in lab["arms"])]
    sections=["parts","from_topk","from_logits"]
    d=dict(arms={},verified=False,study=lab["study"],index=lab["index"],bus=lab["bus"],
           control=lab["binaries"]["p_top8"]["gate"],rounds=lab["rounds"])
    if profile is not None:
        assert profile["case"]==191 and all(lab[x]==profile[x] for x in ("study","bus","index","device"))
        hw=machine(profile)
        d.update(pmc_site=191,calibration=hw["raw_per_MiB"],hardware={})
        nodes={k["name"]:k for k in profile["kernels"]}
    for key in ["p_top8",*keys]:
        checks=[t["checks"][key] for t in trials]
        assert all(r["gate_bits"]==65536*768 and r["ok"] and r["exact"] for r in checks)
        peak={k:max(x[k] for x in checks) for k in ("product_l2","down_l2","output_l2")}
        assert max(peak.values())<.01
        kset=lab["binaries"][key]
        assert {k:v for k,v in kset.items() if k!="gate"}=={
            k:v for k,v in lab["binaries"]["p_top8"].items() if k!="gate"}
        gate=kset["gate"]
        r=lab["isa"][gate["sha256"]]
        assert r["waves"]==8 and r["spills"]==gate["spills"]==0 and r["vgprs"]==gate["vgprs"]
        entry=dict(worst=peak,gate=gate,limit=r["limit"],lds=r["lds"],compared={})
        d["arms"][key]=entry
        refs=["p_top8"]
        if key in COL_GATE:
            scheme,direct=COL_GATE[key]
            receipt=lab["col_gate"][str(scheme)]
            assert receipt["scheme"]==scheme
            assert receipt["direct" if direct else "unchanged"]==gate["sha256"]
            assert gate["vgprs"]==receipt["vgprs"][int(direct)]
            assert r["lds"]==receipt["shared"][int(direct)]
            entry["code"]=receipt["code"][int(direct)]
            refs+=["p_issue"]
            if direct: refs.append("p_col%db"%scheme)
        if key!="p_top8":
            for ref in refs:
                entry["compared"][ref]={metric:pair(trials,metric,ref,key,lab["rounds"])
                                        for metric in sections}
        if profile is not None:
            name="gate_"+key
            node=nodes[name]
            assert node["code"]==gate and node["threads"]==512 and node["grid"]==639*6
            assert node["reported"]["scr"]==0 and node["reported"]["lds"]==r["lds"]==node["lds"]
            assert node["symbol"]==r["name"]
            d["hardware"][key]=hw["kernels"][name]
    d["verified"]=True
    return d


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("timing",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--pmc",type=Path)
    a=p.parse_args()
    data=(a.timing/"ffn-lab.json").read_bytes()
    other=(a.pmc/"ffn-pmc.json").read_bytes() if a.pmc else None
    result=report(json.loads(data),json.loads(other) if other else None)
    result["source_sha256"]=sha256(data).hexdigest()
    if other: result["pmc_sha256"]=sha256(other).hexdigest()
    with a.output.open("x") as h: json.dump(result,h,sort_keys=True,allow_nan=False)
