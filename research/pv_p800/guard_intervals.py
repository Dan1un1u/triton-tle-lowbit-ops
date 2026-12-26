"""Intersect the device's output normalization with each of the host intervals.

Reparse both completed XProfiler traces. Store times in microseconds relative
to the same layer's normalize_scatter, never a PID, prompt or absolute time.
No access to XPU devices is required. Kernel and host clocks are as recorded.
"""
import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

CHUNKS=("P1","P2","P3","P4")
SCOPE=("COMPACT_COMPUTE_SUBMIT","RANGE_FLAGS_READ","REPAIR_PLAN")
NORM="normalize_scatter"


def intersection(x,y):
    return max(0.,min(x[1],y[1])-max(x[0],y[0]))


def statistics(rows):
    assert len(rows)==192
    result={}
    for i,r in enumerate(rows):
        assert (r["block"],r["layer"])==(i//48+1,i%48)
        assert r["normal"][0]==0. and r["normal"][1]>0.
        for k in SCOPE:
            left,right=r[k]
            assert -50000<left<right<50000
        assert r[SCOPE[0]][1]<=r[SCOPE[1]][0]<=r[SCOPE[1]][1]<=r[SCOPE[2]][0]
    for name in ("all",*CHUNKS):
        active=[r for r in rows if name=="all" or int(name[1])==r["block"]]
        times=[r["normal"][1] for r in active]
        assert len(active)==(192 if name=="all" else 48)
        info=dict(normal_ms=sum(times)*.001,median_us=median(times))
        info["read_done_before_norm_end"]=sum(r[SCOPE[1]][1]<r["normal"][1] for r in active)
        info["plan_fully_during_norm"]=sum(0<=r[SCOPE[2]][0] and r[SCOPE[2]][1]<=r["normal"][1] for r in active)
        info["plan_start_from_norm_start_us"]=median(r[SCOPE[2]][0] for r in active)
        info["norm_remaining_at_plan_end_us"]=median(r["normal"][1]-r[SCOPE[2]][1] for r in active)
        for scope in SCOPE:
            overlaps=[intersection(r[scope],r["normal"]) for r in active]
            info[scope]=dict(host_ms=sum(r[scope][1]-r[scope][0] for r in active)*.001,
                             overlaps=sum(t>0 for t in overlaps),overlap_ms=sum(overlaps)*.001)
        assert sum(info[k]["overlap_ms"] for k in SCOPE)<=info["normal_ms"]+1.e-6
        result[name]=info
    return result


def read_trace(file):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"benchmarks/kunlun_p800/harness"))
    from collect_current_paired_phases import (read_events, is_user_range, read_prefix,
                                             single_xpu_track, is_xpu0_device_event)
    fields=defaultdict(list)
    phases={}
    tracks=set()
    for event in read_events(file):
        if event.get("ph")!="X" or event.get("dur",0.)<=0.:
            continue
        tag=event.get("name","")
        if tag!=NORM and not tag.startswith("P800_"):
            continue
        start=event["ts"]
        period=start,start+event["dur"]
        if is_xpu0_device_event(event):
            tracks.add(event["pid"])
            if tag==NORM:
                fields["normal"].append(period)
        elif is_user_range(event):
            phase=read_prefix(tag,"portable")
            if phase:
                assert phase not in phases
                phases[phase]=period
            elif tag.removeprefix("P800_SCOPE_") in SCOPE:
                fields[tag.removeprefix("P800_SCOPE_")].append(period)
    single_xpu_track(tracks)
    assert len(phases)==131
    records=[]
    for j,key in enumerate(CHUNKS,1):
        a,b=phases[key]
        windows={k:sorted((l,r) for l,r in fields[k] if a<=l<r<=b) for k in (*SCOPE,"normal")}
        assert all(len(v)==48 for v in windows.values())
        for i in range(48):
            base=windows["normal"][i][0]
            row={k:[l-base,r-base] for k,w in windows.items() for l,r in [w[i]]}
            assert i==0 or windows[SCOPE[0]][i][0]>windows["normal"][i-1][1]
            records.append(dict(block=j,layer=i,**row))
    return records


def audit(arms,guide):
    assert set(arms)==set(guide)=={"drain","early-flags"}
    output={}
    for arm,data in arms.items():
        ref=guide[arm]
        assert data["request"]==ref["request_sha"] and data["proof"]==ref["report_sha"]
        assert ref["clock_warnings"]==0
        computed=statistics(data["rows"])
        for name,stats in computed.items():
            scopes=ref["scope"] if name=="all" else ref["per_chunk"][name]
            for field in SCOPE:
                assert math.isclose(scopes[field]["host_scope_ms"],stats[field]["host_ms"],abs_tol=1.e-5)
                assert scopes[field]["recorded_device_overlap_ms"]+1.e-5>=stats[field]["overlap_ms"]
        output[arm]=computed
    return output


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions are required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ordinary",type=Path)
    p.add_argument("early",type=Path)
    p.add_argument("profile",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    assert not args.out.exists()
    guide=json.loads(args.profile.read_bytes())
    arms={}
    for base,arm in ((args.ordinary,"drain"),(args.early,"early-flags")):
        tag="split-decode-route-scope-profile"
        src=base/"run"
        binary=src/"traces"/(tag+".device.json")
        proof={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
               (src/"results"/(tag+".json"),src/"profile-phases.json",src/"scope-phases.json")}
        arms[arm]=dict(rows=read_trace(binary),request=guide[arm]["request_sha"],proof=proof)
    values=audit(arms,guide)
    args.out.write_text(json.dumps(dict(arms=arms,summary=values),separators=(",",":"),allow_nan=False)+"\n")
    print({k:v["all"] for k,v in values.items()})
