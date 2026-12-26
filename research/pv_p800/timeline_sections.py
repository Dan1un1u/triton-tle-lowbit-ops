"""Compact each profiler phase to one device lane for offline timing analysis.

The event names and absolute intervals stay in the private run tree. Only
the reduced, name-free API measurements are suitable for publication.
"""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def condense(trace):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"benchmarks/kunlun_p800/harness"))
    from collect_current_paired_phases import (read_events, is_user_range, read_prefix,
                                             single_xpu_track, is_xpu0_device_event)
    phases={}
    events=[]
    devices=set()
    for e in read_events(trace):
        if e.get("ph")!="X":
            continue
        start=e["ts"]
        dur=e["dur"]
        name=e.get("name","")
        phase=read_prefix(name,"portable")
        if phase and is_user_range(e):
            assert phase not in phases
            phases[phase]=start,start+dur
        if is_xpu0_device_event(e):
            devices.add(e["pid"])
            if phase or name.startswith("P800_SCOPE_"):
                name="__unresolved_range_alias__"
            events.append((start,dur,name,e["cat"]))
    single_xpu_track(devices)
    assert set(phases)=={f"P{i}" for i in range(1,5)}|{f"D{i:03d}" for i in range(1,128)}
    events.sort()
    series={}
    seen=Counter()
    cursor=0
    for key,(left,right) in sorted(phases.items(),key=lambda part:part[1]):
        while cursor<len(events) and events[cursor][0]<left:
            cursor+=1
        selected=[]
        while cursor<len(events) and events[cursor][0]<right:
            ts,d,name,cat=events[cursor]
            assert ts+d<=right+.01 and d>=0
            # Use the same stored-clock endpoints as the phase verifier.
            # Summing the decimal dur field directly retains sub-tick
            # fractions and slowly diverges over ~108k Decode events.
            stop=min(right,ts+d)
            selected.append((ts-left,stop-ts,name,cat))
            seen[cat]+=1
            cursor+=1
        assert selected
        series[key]=dict(period_us=right-left,events=selected)
    return dict(windows=series,tracks=seen)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    assert __debug__ and not a.out.exists()
    out=condense(a.root/"run/traces/split-decode-route-scope-profile.device.json")
    out["profile"]=hashlib.sha256((a.root/"run/profile-phases.json").read_bytes()).hexdigest()
    a.out.write_text(json.dumps(out,separators=(",",":"),allow_nan=False))
    print("Compressed",len(out["windows"]),out["tracks"])
