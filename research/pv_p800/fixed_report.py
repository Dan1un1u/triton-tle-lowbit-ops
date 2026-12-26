"""Audit handoff fixed-trajectory comparisons. Do not mix with natural timings.

Give one name=case-folder per setting, with bf16/w8a8/frozen first.
Each folder contains replay_case.py's fixed.json, and for research candidates
also boundary.json. Same physical card throughout the table; no fixed card ID.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from evidence import EARLY, LONG, FROZEN, METRICS, read


def good_ms(item):
    clocks=item["ms"]
    for k in ("bf16","fp16","custom"):
        assert math.isfinite(clocks[k]) and clocks[k]>0
        assert math.isclose(clocks[k],median(item["samples"][k]),rel_tol=1.e-6)
        assert math.isclose(item["relative"][k],clocks[k]/clocks["custom"],rel_tol=1.e-6)


def check_trajectory(name,d,ref):
    """Validate one nine-run measurement in a same-card comparison."""
    m=d["formal"]
    for k in ("board","version","request","mode"):
        assert m[k]==ref[k],(name,k)
    assert m["n"]==len(m["seconds"])==9
    for col,k in enumerate(METRICS):
        assert all(math.isfinite(a[col]) and a[col]>0 for a in m["seconds"])
        assert math.isclose(median(a[col] for a in m["seconds"]),m["medians"][k],rel_tol=1.e-7)
    if name in ("bf16","w8a8"):
        assert "k640" not in m
    else:
        assert m["audited_rows"]==18 and m["internal_route"]=="candidate"
        assert m["launches_per_request"]==LONG and m["early_per_request"]==EARLY
        assert len(m["k640"])==len(m["early_sha"])==64
        if name in ("frozen","aa","correct"):
            assert m["k640"]==FROZEN
        else:
            assert m["k640"]==d["binary"] and m["board"]==d["board"]
            assert len(m["layout_proof"]["candidate"])==4
            for id in ("144","191"):
                r=d["tail"][id]
                assert r["independently_checked_guard"] and r["verified_full_writes"]
                assert r["context"]==32768 and r["candidate_fallback_tiles"]>=0
                assert set(r["timing"])=={"stock_main","candidate_main","stock_finish","candidate_finish"}
                for phase in r["timing"].values():
                    samples=phase["samples_ms"]
                    assert len(samples)==9 and all(math.isfinite(v) and v>0 for v in samples)
                    assert math.isclose(phase["ms"],median(samples),rel_tol=1.e-6)
                assert r["pytorch"]["checked_values"]==33554432 and 0<=r["pytorch"]["l2"]<.01
    return m


def check_record(name,d,ref):
    """In addition to fixed-route diagnostics, check full physical page replays."""
    m=check_trajectory(name,d,ref)
    if name not in ("bf16","w8a8","frozen","aa","correct"):
        for phase,contexts in (("four-0",("8192","16384","24576","32768")),("tail-47",("32768",))):
            g=d[phase]
            assert g["after_aggregate_audit"] and g["short_sha"]==m["early_sha"]
            assert g["history"]=={key:m["k640"] for key in contexts if key in LONG}
            assert set(g["by_context"])==set(contexts)
            for block in (g["aggregate"],*g["by_context"].values()):
                good_ms(block)
                good_ms(block["host"])
            for c in contexts:
                q=g["by_context"][c]["pytorch"]
                assert q["checked_values"]==33554432 and q["l2"]<.01
    return m


def summarize(records):
    assert list(records)[:3]==["bf16","w8a8","frozen"]
    ref=records["bf16"]["formal"]
    result={}
    for name,d in records.items():
        m=check_record(name,d,ref)
        times=m["medians"]
        rec=dict(seconds=times)
        for base in ("bf16","w8a8","frozen"):
            sec=records[base]["formal"]["medians"]
            rec["vs_"+base]={k:sec[k]/times[k] for k in METRICS}
            rec["saved_ms_"+base]={k:1000*(sec[k]-times[k]) for k in METRICS}
        rec["margin_to_1p5_ms"]=1000*(ref["medians"]["wall_s"]/1.5-times["wall_s"])
        print(name,*[round(times[k],6) for k in METRICS],round(rec["vs_bf16"]["wall_s"],5))
        result[name]=rec
    return dict(speedup="ratio of per-configuration medians",warm_runs_per_arm=9,board=ref["board"],
               trajectory="fixed input and forced output",summary=result,evidence=records)


def record(path):
    src=path/"fixed.json" if path.is_dir() else path
    doc=read(src)
    if path.is_dir():
        extra=path/"boundary.json"
        if extra.is_file():
            detail=read(extra)
            assert all(detail[k]==item for k,item in doc.items())
            doc=detail
        case=path/"case.json"
        if case.is_file():
            doc["recipe"]=read(case)
            assert doc["recipe"]["board"]==doc["formal"]["board"]
    return doc


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("inputs",nargs="+")
    args=p.parse_args()
    records={k:record(Path(v)) for k,v in (x.split("=",1) for x in args.inputs)}
    assert len(records)==len(args.inputs)
    args.output.write_bytes((json.dumps(summarize(records),indent=2,allow_nan=False)+"\n").encode())
