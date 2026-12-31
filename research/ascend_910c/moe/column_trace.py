"""Locate the HCCL portion overlapped by Down and its cost to Down in the same trace."""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
import re
from pathlib import Path
from statistics import median


def span(row):
    t=round(Decimal(row["Start Time(us)"].strip())*1000)
    return t,t+round(Decimal(row["Duration(us)"])*1000)


def intervals(seq):
    end=0
    for a,b in sorted(seq):
        if a<end:
            raise ValueError("double-counted timeline")
        end=b
    return seq


def stats(seq):
    mat=intervals([span(r) for r in seq if r["Name"]=="grouped_live"])
    tp=intervals([span(r) for r in seq if r["Name"].startswith("hcom_allReduce")])
    join=[span(r) for r in seq if r["Name"].startswith(("aclnnCat","moe_join_"))]
    restore=[span(r) for r in seq if r["Name"].startswith(("route_restore_","moe_decode_rows_"))]
    start=span(seq[0])[0]
    end=max(b for _,b in mat+tp+join+restore)
    assert mat and restore and mat[0][0]>start
    def elapsed(group):
        return sum(b-a for a,b in group)
    both=sum(max(0,min(b,d)-max(a,c)) for a,b in mat for c,d in tp)
    assert both<=min(elapsed(mat),elapsed(tp))
    return {k:round(v/1000,3) for k,v in dict(
        span=end-start,prepare=mat[0][0]-start,down=elapsed(mat),restore=elapsed(restore),
        communication=elapsed(tp),down_and_communication=both,
        after_last_restore=end-restore[-1][1],join=elapsed(join)).items()}


def panel_stats(seq, name, parts):
    row=stats(seq)
    mat=[r for r in seq if r["Name"]=="grouped_live"]
    if len(mat)!=parts or (name.startswith("packed:")!=(row["communication"]>0)):
        raise ValueError(f"unmatched panel capture {name}")
    # Sum disjoint launches of the same pipe only. The active times in
    # different columns overlap and are not components of the wall time.
    for key in mat[0]:
        if key.startswith(("aic_", "aicore_", "aiv_")) and key.endswith("_time(us)"):
            try:
                total=sum(float(r[key]) for r in mat)
                if total:
                    row[key[:-4]]=round(total,3)
            except (ValueError,TypeError):
                continue
    return row


def panel_cycles(seq):
    # With graph-recorded mixed kernels CANN can expose ratios and total
    # cycles but zero block counts and times. Retain cycles in their own
    # units. A zero total is missing instrumentation, not zero work.
    mat=[r for r in seq if r["Name"]=="grouped_live"]
    out={}
    for part in ("aic","aiv"):
        try:
            ticks=[int(r[part+"_total_cycles"]) for r in mat]
        except (ValueError,KeyError):
            continue
        if not ticks or min(ticks)==0:
            continue
        out[part+"_total"]=sum(ticks)
        for key in mat[0]:
            if key.startswith(part+"_") and key.endswith("_ratio"):
                ratios=[float(r[key]) for r in mat]
                out[key[:-6]]=round(sum(r*t for r,t in zip(ratios,ticks,strict=True)))
    return out


def parse(folder,layer):
    results={}
    for rank in (0,1):
        micro=json.loads((folder/f"micro{rank}.json").read_bytes())
        r,=[s for s in micro["records"] if s["layer"]==layer]
        panel="logical_512" in r
        if panel:
            assert r["graph"] and r["bitwise"]
            order=[o["name"] for o in r["samples"] if o["step"]==0]
            assert len(set(order))==len(order)>0
        else:
            assert r["exact_local"] and r["exact_tp"]
            order=["base",*r["variants"]]
        f,=folder.glob(f"trace{rank}-layer{layer}/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv")
        with f.open(encoding="utf-8-sig") as fh:
            data=sorted(csv.DictReader(fh),key=lambda r:span(r)[0])
        if panel:
            for rec in data:
                rec["Name"]=re.sub(r"^(prepare_and_clear|grouped_live)_\d+$",r"\1",rec["Name"])
        starts=[i for i,r in enumerate(data) if r["Name"]=="prepare_and_clear"]+[len(data)]
        assert len(starts)==len(order)*4+1
        by_name={}
        for i,name in enumerate(order):
            pieces=[data[starts[j]:starts[j+1]] for j in range(i*4,i*4+4)]
            if panel:
                tag=name.split(":")[1]
                vals=[panel_stats(p,name,len(r["variants"][tag]["parts"])) for p in pieces]
            else:
                vals=[stats(p) for p in pieces]
            by_name[name]=dict(all_us=vals,median_us={k:median(v[k] for v in vals) for k in vals[0]})
            if panel:
                cycles=[panel_cycles(p) for p in pieces]
                common=set.intersection(*(set(x) for x in cycles))
                by_name[name].update(all_cycles=cycles,median_cycles={
                    k:median(v[k] for v in cycles) for k in sorted(common)})
        results[rank]=dict(trace=sha256(f.read_bytes()).hexdigest(),groups=by_name)
    med={}
    for n in results[0]["groups"]:
        halves=[item["groups"][n]["median_us"] for item in results.values()]
        med[n]={k:round(median(v[k] for v in halves),3) for k in halves[0]}
    out=dict(layer=layer,ranks=results,median_us=med)
    if panel:
        out["median_cycles"]={}
        for n in med:
            halves=[item["groups"][n]["median_cycles"] for item in results.values()]
            out["median_cycles"][n]={k:median(v[k] for v in halves) for k in halves[0] if k in halves[1]}
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("layer",type=int)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(parse(a.folder,a.layer),indent=2)+"\n")
