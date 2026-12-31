"""Extract startup, transfer, CPU preparation and accelerator-memory receipts.
Use only on the original measured host. Export the resulting aggregates only.
"""
import argparse
import json
import re
from pathlib import Path
from statistics import median

import tally


def cold(job):
    f=job/"requests.json"
    a=tally.read(f)
    plan=tally.read(job/"ffn-plan.json")
    assert a["complete"] and a["ffn_proof"]==plan["proof"]
    g=a["ffn_graphs"]
    single=plan["standalone"]
    assert g.get("standalone",False)==single
    assert plan["telemetry"] and all(x["audit"]["graph_replays"]==127 for x in a["samples"])
    packing=g["packing"]
    assert packing["layers"]==48 and packing["bytes"]==9*1024**3
    if single:
        assert packing["per_layer"] and packing["extra_allocated"]==0
        assert a["single_copy"]["copies"]==1 and packing["largest_live_scratch"]==384*1024**2
    else:
        assert packing["extra_allocated"]==packing["bytes"]
    source=job.parent/(job.name+".device.json")
    trace=tally.read(source)
    captures=trace["samples"]
    assert len(captures)>1 and all(x["ns"]<y["ns"] for x,y in zip(captures,captures[1:]))
    first=captures[0]["ns"]
    boundaries=[v["ffn_clock"] for v in a["warmup"]+a["samples"]]
    assert all(first<=x<y for x,y in boundaries)
    assert all(x[1]<y[0] for x,y in zip(boundaries,boundaries[1:]))
    warm=boundaries[0][0]
    start=a["samples"][0]["ffn_clock"][0]
    end=a["samples"][-1]["ffn_clock"][1]
    def usage(lo,hi):
        rows=[t for t in captures if lo<=t["ns"]<hi and "used_MiB" in t]
        values=[t["used_MiB"] for t in rows]
        assert values
        return dict(samples=len(rows),median_mib=median(values),max_mib=max(values))
    s=(job/("stage.log" if a["natural"] else "model.log")).read_text(errors="replace")
    def value(pattern):
        matches=re.findall(pattern,s)
        return float(matches[0]) if len(matches)==1 else None
    libs={}
    for k,h in plan["proof"]["libraries"].items():
        fso=job/(k+".so")
        assert tally.sha(fso)==h
        libs[k]=dict(sha256=h,bytes=fso.stat().st_size)
    return dict(study=plan["study"]["source"],requests=tally.sha(f),device=tally.sha(source),
        task=plan["task"],standalone=single,single_copy=plan.get("pack_per_layer",False),
        library_sizes=libs,packing=packing,additional_graph_bytes=g["extra_reserved"],
        additional_graph_capture_s=g["extra_capture_seconds"],
        observation_period_s=trace["period"],inputs=len(a["samples"]),
        time_to_warmup_s=(warm-first)*1e-9,time_to_samples_s=(start-first)*1e-9,
        warmups=len(a["warmup"]),preparation=usage(first,start),measured=usage(start,end),
        load_weights_s=value(r"Loading weights took ([\d.]+) seconds"),
        engine_init_s=value(r"init engine [^\n]*? took ([\d.]+) seconds"))


def split_builds(build,production,endpoint):
    """Keep the separately tested FP16 endpoint out of engine build costs."""
    core=build.copy()
    isolated={}
    if endpoint is not None:
        assert "ffn_public_wave" not in production
        item=core.pop("ffn_public_wave")
        assert item["binary"]==endpoint["sha256"]
        assert all(item[k]==endpoint[k] for k in ("isa","source"))
        assert item["seconds_with_isa"]>0 and item["size"]>0
        isolated["ffn_public_wave"]=item
    assert {k:v["binary"] for k,v in core.items()}==production
    return core,isolated


def builds(jobs):
    b={}
    for job in jobs:
        for f in job.glob("ffn*-build.json"):
            name=f.name.removesuffix("-build.json")
            obj=tally.read(f)
            assert tally.sha(job/(name+".so"))==obj["binary"]
            assert tally.sha(job/(name+".hip"))==obj["source"]
            assert tally.sha(job/(name+".s"))==obj["isa"]
            b[name]=obj
    return b


if __name__=="__main__":
    if not __debug__: raise RuntimeError("checks required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("jobs",type=Path,nargs="+")
    p.add_argument("--lab",type=Path,nargs="+",required=True)
    args=p.parse_args()
    libs=builds(args.lab)
    out=dict(build=libs,runs={})
    for d in args.jobs:
        record=cold(d)
        for name,v in record["library_sizes"].items():
            assert libs[name]["binary"]==v["sha256"]
        out["runs"][d.name]=record
        print(d.name,record["inputs"],round(record["time_to_samples_s"],1),
              record["measured"]["max_mib"],record["load_weights_s"],record["engine_init_s"])
    with args.output.open("x") as handle:
        json.dump(out,handle,indent=1,allow_nan=False)
